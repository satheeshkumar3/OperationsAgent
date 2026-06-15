from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any, Literal, TypedDict

logger = logging.getLogger(__name__)

from langgraph.graph import END, START, StateGraph

from app.models import AgentChatResponse, ConversationTurn, GuardrailDecision, WorkflowStep
from app.observability.trace_context import set_trace_id
from app.approval.service import ApprovalService
from app.observability.metrics import AgentMetrics
from app.services.cost_tracker import calculate_llm_cost
from app.services.guardrail_service import GuardrailService
from app.services.llm_service import CONFIDENCE_THRESHOLD, LlmService
from app.services.memory.base import MemoryService
from app.services.observability_service import ObservabilityService
from app.services.response_cache import ResponseCache
from app.services.retrieval_chat_service import RetrievalChatService
from app.services.tool_calling_service import ToolCallingService
from app.services.workflow_router import WorkflowRouter
from app.tools.base import ActionTool

_REACT_MAX_STEPS = 3   # maximum tool calls in one ReAct loop


class AgentGraphState(TypedDict, total=False):
    trace_id:         str
    started_at:       float
    node_timings:     dict[str, int]
    llm_tokens:       int
    message:          str
    rewritten_query:  str
    intents:          list[str]        # detected sub-intents (multi-intent)
    intent_index:     int              # which intent we're currently processing
    intent_contexts:  list[str]        # accumulated context from each intent
    session_id:       str
    username:         str
    user_scopes:      list[str]
    history:          list[ConversationTurn]
    guardrail:        GuardrailDecision
    route:            str
    route_confidence: float
    context:          str
    source:           str
    reply:            str
    grounding_passed: bool
    # ReAct loop state
    react_step:       int
    react_scratchpad: list[dict]       # [{"thought":"...","action":"...","observation":"..."}]
    react_done:       bool
    steps:            list[WorkflowStep]


class LangGraphAgentService:
    def __init__(
        self,
        retrieval_chat_service: RetrievalChatService,
        tool_calling_service: ToolCallingService,
        memory_service: MemoryService,
        guardrail_service: GuardrailService,
        observability_service: ObservabilityService,
        workflow_router: WorkflowRouter,
        llm_service: LlmService,
        checkpointer: object | None = None,
        approval_service: ApprovalService | None = None,
        action_tool_registry: dict[str, ActionTool] | None = None,
        agent_metrics: AgentMetrics | None = None,
        response_cache: ResponseCache | None = None,
    ) -> None:
        self.retrieval_chat_service = retrieval_chat_service
        self.tool_calling_service   = tool_calling_service
        self.memory_service         = memory_service
        self.guardrail_service      = guardrail_service
        self.observability_service  = observability_service
        self.workflow_router        = workflow_router
        self.llm_service            = llm_service
        self.checkpointer           = checkpointer
        self.approval_service       = approval_service
        self.action_tool_registry   = action_tool_registry or {}
        self.metrics                = agent_metrics
        self.response_cache         = response_cache
        self.graph                  = self._build_graph()

    # ── Graph construction ────────────────────────────────────────────────────

    def _build_graph(self):
        b = StateGraph(AgentGraphState)

        b.add_node("load_memory",         self._load_memory)
        b.add_node("evaluate_guardrails", self._evaluate_guardrails)
        b.add_node("detect_intents",      self._detect_intents)
        b.add_node("route_request",       self._route_request)
        b.add_node("rewrite_query",       self._rewrite_query)
        b.add_node("execute_action",      self._execute_action)
        # ReAct loop nodes (replace single execute_tool)
        b.add_node("react_plan",          self._react_plan)
        b.add_node("react_act",           self._react_act)
        b.add_node("retrieve_knowledge",  self._retrieve_knowledge)
        b.add_node("basic_chat",          self._basic_chat)
        b.add_node("synthesize_reply",    self._synthesize_reply)
        b.add_node("check_grounding",     self._check_grounding)
        b.add_node("block_request",       self._block_request)
        b.add_node("finalize",            self._finalize)

        b.add_edge(START,                  "load_memory")
        b.add_edge("load_memory",          "evaluate_guardrails")
        b.add_conditional_edges(
            "evaluate_guardrails",
            self._guardrail_branch,
            {"blocked": "block_request", "allowed": "detect_intents"},
        )
        b.add_edge("detect_intents",       "route_request")
        b.add_conditional_edges(
            "route_request",
            self._route_branch,
            {
                "action":    "execute_action",
                "tool":      "rewrite_query",
                "retrieval": "rewrite_query",
                "basic":     "basic_chat",
                "clarify":   "basic_chat",
            },
        )
        b.add_conditional_edges(
            "rewrite_query",
            self._post_rewrite_branch,
            {"tool": "react_plan", "retrieval": "retrieve_knowledge"},
        )
        # ReAct loop
        b.add_edge("react_plan",           "react_act")
        b.add_conditional_edges(
            "react_act",
            self._react_should_continue,
            {"continue": "react_plan", "done": "synthesize_reply"},
        )
        b.add_edge("execute_action",       "finalize")
        b.add_edge("retrieve_knowledge",   "synthesize_reply")
        b.add_edge("basic_chat",           "finalize")
        b.add_edge("synthesize_reply",     "check_grounding")
        b.add_edge("check_grounding",      "finalize")
        b.add_edge("block_request",        "finalize")
        b.add_edge("finalize",             END)

        if self.checkpointer is not None:
            return b.compile(checkpointer=self.checkpointer)
        return b.compile()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _t(self, state: AgentGraphState, node: str, t0: float) -> dict[str, int]:
        timings = dict(state.get("node_timings") or {})
        timings[node] = int((time.perf_counter() - t0) * 1000)
        return timings

    def _step(self, state: AgentGraphState, name: str) -> list[WorkflowStep]:
        return [*state.get("steps", []), WorkflowStep(name=name, status="completed")]

    def _query(self, state: AgentGraphState) -> str:
        return state.get("rewritten_query") or state["message"]

    # ── Nodes ─────────────────────────────────────────────────────────────────

    async def _load_memory(self, state: AgentGraphState) -> AgentGraphState:
        t = time.perf_counter()
        history = await self.memory_service.get_history(state["session_id"])
        return {"history": history, "steps": self._step(state, "load_memory"),
                "node_timings": self._t(state, "load_memory", t)}

    async def _evaluate_guardrails(self, state: AgentGraphState) -> AgentGraphState:
        t = time.perf_counter()
        try:
            guardrail = await self.guardrail_service.evaluate_full(
                message=state["message"],
                username=state.get("username", "anonymous"),
                session_id=state.get("session_id"),
            )
        except Exception:
            logger.exception("Guardrail evaluation failed — denying by default")
            guardrail = GuardrailDecision(allowed=False, reason="Guardrail error", category="error")
            if self.metrics:
                self.metrics.record_error(route="unknown", error_type="guardrail_error")
        return {"guardrail": guardrail, "steps": self._step(state, "evaluate_guardrails"),
                "node_timings": self._t(state, "evaluate_guardrails", t)}

    def _guardrail_branch(self, state: AgentGraphState) -> Literal["blocked", "allowed"]:
        return "allowed" if state["guardrail"].allowed else "blocked"

    async def _detect_intents(self, state: AgentGraphState) -> AgentGraphState:
        """Detect whether the message has multiple independent intents."""
        t = time.perf_counter()
        intents = await self.llm_service.detect_intents(
            state["message"], state.get("history", [])
        )
        return {
            "intents":         intents,
            "intent_index":    0,
            "intent_contexts": [],
            "steps":           self._step(state, "detect_intents"),
            "node_timings":    self._t(state, "detect_intents", t),
        }

    async def _route_request(self, state: AgentGraphState) -> AgentGraphState:
        t = time.perf_counter()
        # Route based on primary intent (first sub-query)
        primary = state.get("intents", [state["message"]])[0]
        confidence = 1.0
        try:
            if self.llm_service.enabled:
                route, confidence = await self.llm_service.classify_route(
                    primary, state.get("history", [])
                )
                if not route:
                    route = self.workflow_router.route(primary)
                    confidence = 1.0
            else:
                route = self.workflow_router.route(primary)
        except Exception:
            logger.exception("Route classification failed — using keyword router")
            route = self.workflow_router.route(primary)
            confidence = 1.0

        if confidence < CONFIDENCE_THRESHOLD and route not in ("action", "basic"):
            return {
                "route": "clarify", "route_confidence": confidence,
                "reply": (
                    "I'm not sure what you're looking for. Could you clarify:\n"
                    "• **Look up data** — customers, accounts, transactions?\n"
                    "• **Read a policy** — KYC, AML, compliance?\n"
                    "• **Perform an action** — freeze, unfreeze, flag an account?"
                ),
                "source": "clarification",
                "steps": self._step(state, "route_clarify"),
                "node_timings": self._t(state, "route_request", t),
            }

        return {"route": route, "route_confidence": confidence,
                "steps": self._step(state, f"route_{route}"),
                "node_timings": self._t(state, "route_request", t)}

    def _route_branch(self, state: AgentGraphState) -> Literal["action","tool","retrieval","basic","clarify"]:
        route = state.get("route", "basic")
        if route == "clarify":
            return "clarify"
        if route not in {"action", "tool", "retrieval", "basic"}:
            return "basic"
        return route  # type: ignore[return-value]

    async def _rewrite_query(self, state: AgentGraphState) -> AgentGraphState:
        t = time.perf_counter()
        primary = state.get("intents", [state["message"]])[0]
        rewritten = await self.llm_service.rewrite_query(primary, state.get("history", []))
        return {"rewritten_query": rewritten,
                "steps": self._step(state, "rewrite_query"),
                "node_timings": self._t(state, "rewrite_query", t)}

    def _post_rewrite_branch(self, state: AgentGraphState) -> Literal["tool", "retrieval"]:
        return "tool" if state.get("route") == "tool" else "retrieval"

    # ── ReAct loop ────────────────────────────────────────────────────────────

    async def _react_plan(self, state: AgentGraphState) -> AgentGraphState:
        """LLM decides which tool to call next given the scratchpad so far."""
        t = time.perf_counter()
        scratchpad = state.get("react_scratchpad", [])
        step       = state.get("react_step", 0)
        query      = self._query(state)

        available_tools = self.tool_calling_service.tool_registry.list_names()

        # Build scratchpad text for the LLM
        pad_text = ""
        for entry in scratchpad:
            pad_text += (
                f"\nThought: {entry.get('thought','')}"
                f"\nAction: {entry.get('action','')}"
                f"\nObservation: {entry.get('observation','')[:400]}\n"
            )

        prompt = (
            "You are a banking operations AI deciding which tool to call next.\n\n"
            f"User request: {query}\n"
            f"Available tools: {', '.join(available_tools)}\n"
            f"Steps taken so far ({step}/{_REACT_MAX_STEPS}):\n{pad_text or '(none yet)'}\n\n"
            "Decide the next action. If you already have enough information to answer, set done=true.\n"
            "Respond ONLY with valid JSON:\n"
            '{"thought": "<why>", "action": "<tool_name or none>", "action_input": "<natural language query for the tool>", "done": false}'
        )

        if not self.llm_service.enabled or step >= _REACT_MAX_STEPS:
            return {
                "react_done":       True,
                "react_step":       step,
                "react_scratchpad": scratchpad,
                "steps":            self._step(state, f"react_plan_step_{step}"),
                "node_timings":     self._t(state, "react_plan", t),
            }

        try:
            reply, tokens = await self.llm_service.provider.generate(
                system_prompt=prompt,
                messages=[ConversationTurn(role="user", message=query)],
                temperature=0.0,
                max_tokens=120,
            )
            clean = re.sub(r"```[a-z]*\n?|```", "", reply.strip())
            data  = json.loads(clean)
            done  = bool(data.get("done", False))
            action       = str(data.get("action", "none")).strip()
            action_input = str(data.get("action_input", query)).strip()
            thought      = str(data.get("thought", "")).strip()
        except Exception as exc:
            logger.debug("ReAct plan failed (%s) — marking done", exc)
            done = True
            action = "none"
            action_input = query
            thought = "Planning failed"
            tokens = 0

        new_entry = {"thought": thought, "action": action, "action_input": action_input, "observation": ""}
        return {
            "react_done":       done or action == "none",
            "react_step":       step + 1,
            "react_scratchpad": [*scratchpad, new_entry],
            "llm_tokens":       state.get("llm_tokens", 0) + tokens,
            "steps":            self._step(state, f"react_plan_step_{step}"),
            "node_timings":     self._t(state, "react_plan", t),
        }

    async def _react_act(self, state: AgentGraphState) -> AgentGraphState:
        """Execute the tool chosen by react_plan and record the observation."""
        t          = time.perf_counter()
        scratchpad = list(state.get("react_scratchpad", []))

        if not scratchpad or state.get("react_done"):
            return {"steps": self._step(state, "react_act_skip"),
                    "node_timings": self._t(state, "react_act", t)}

        last = scratchpad[-1]
        action       = last.get("action", "none")
        action_input = last.get("action_input", self._query(state))

        if action == "none" or action not in self.tool_calling_service.tool_registry.list_names():
            scratchpad[-1]["observation"] = "(no tool called)"
            return {
                "react_scratchpad": scratchpad,
                "react_done":       True,
                "steps":            self._step(state, "react_act_no_tool"),
                "node_timings":     self._t(state, "react_act", t),
            }

        try:
            tool_response = await self.tool_calling_service.reply(
                action_input, caller_scopes=state.get("user_scopes", [])
            )
            observation = tool_response.reply
        except Exception as exc:
            observation = f"Tool error: {exc}"
            if self.metrics:
                self.metrics.record_error(route="tool", error_type="tool_error")

        scratchpad[-1]["observation"] = observation

        # Accumulate all observations as context for final synthesis
        all_observations = "\n\n".join(
            f"[{e.get('action','?')}]: {e.get('observation','')}"
            for e in scratchpad
            if e.get("observation")
        )

        return {
            "react_scratchpad": scratchpad,
            "context":          all_observations,
            "source":           "tool",
            "steps":            self._step(state, f"react_act_{action}"),
            "node_timings":     self._t(state, "react_act", t),
        }

    def _react_should_continue(self, state: AgentGraphState) -> Literal["continue", "done"]:
        if state.get("react_done") or state.get("react_step", 0) >= _REACT_MAX_STEPS:
            return "done"
        return "continue"

    # ── Other execution nodes ─────────────────────────────────────────────────

    async def _execute_action(self, state: AgentGraphState) -> AgentGraphState:
        t           = time.perf_counter()
        message     = state["message"]
        username    = state.get("username", "anonymous")
        user_scopes = state.get("user_scopes", [])

        if not self.action_tool_registry or self.approval_service is None:
            return {"reply": "Account actions are not available right now.",
                    "source": "agent",
                    "steps": self._step(state, "execute_action_unconfigured"),
                    "node_timings": self._t(state, "execute_action", t)}

        tool = self._select_action_tool(message)
        if tool is None:
            return {"reply": (
                        "I wasn't sure which action you'd like to perform. "
                        "You can ask me to **freeze**, **unfreeze**, or **flag an account for review**. "
                        "Please include the account ID."
                    ),
                    "source": "agent",
                    "steps": self._step(state, "execute_action_unknown"),
                    "node_timings": self._t(state, "execute_action", t)}

        from app.security.scopes import user_has_all_scopes
        if not user_has_all_scopes(user_scopes, tool.required_scopes):
            return {"reply": (
                        f"You don't have permission to perform the '{tool.action_description}' action. "
                        "Contact your administrator to request access."
                    ),
                    "source": "permission-denied",
                    "steps": self._step(state, "execute_action_denied"),
                    "node_timings": self._t(state, "execute_action", t)}

        params: dict[str, str] = {}
        if self.llm_service.enabled:
            params = await self.llm_service.extract_action_params(message, tool.action_name)
        if not params:
            params = tool.extract_params(message)

        record = await self.approval_service.request(
            action=tool.action_name, params=params,
            reason=message, requested_by=username,
        )
        if self.metrics is not None:
            self.metrics.record_approval_submission()

        return {
            "reply": (
                f"Approval request submitted for **{tool.action_description}**.\n"
                f"• Approval ID: `{record.id}`\n"
                f"• Parameters: {params or '(none extracted)'}\n"
                f"• Status: **pending** — authorized user must approve before execution.\n"
                f"• Approve via: `POST /api/v1/approvals/{record.id}/approve`"
            ),
            "source": "approval-pending",
            "steps": self._step(state, "execute_action_pending"),
            "node_timings": self._t(state, "execute_action", t),
        }

    def _select_action_tool(self, message: str):
        normalized  = message.lower()
        priority    = ["freeze_account", "unfreeze_account", "flag_account_for_review"]
        keyword_map = {
            "freeze_account":          ("freeze",),
            "unfreeze_account":        ("unfreeze", "unlock"),
            "flag_account_for_review": ("flag", "review"),
        }
        for name in priority:
            tool = self.action_tool_registry.get(name)
            if tool and any(kw in normalized for kw in keyword_map.get(name, ())):
                return tool
        return None

    async def _retrieve_knowledge(self, state: AgentGraphState) -> AgentGraphState:
        t = time.perf_counter()
        intents  = state.get("intents", [state["message"]])
        contexts = []

        for intent in intents:
            # Rewrite each intent individually for retrieval
            rewritten = state.get("rewritten_query") if len(intents) == 1 else intent
            result = await self.retrieval_chat_service.reply(
                rewritten or intent,
                user_scopes=state.get("user_scopes", []),
            )
            if result.reply:
                contexts.append(result.reply)

        combined_context = "\n\n---\n\n".join(contexts) if contexts else ""
        source = "knowledge-base+llm" if any("llm" in c for c in [combined_context]) else "knowledge-base"

        return {
            "context":      combined_context,
            "source":       source,
            "steps":        self._step(state, "retrieve_knowledge"),
            "node_timings": self._t(state, "retrieve_knowledge", t),
        }

    async def _basic_chat(self, state: AgentGraphState) -> AgentGraphState:
        t = time.perf_counter()
        if state.get("reply"):  # clarification reply already set
            return {"steps": self._step(state, "compose_clarification"),
                    "node_timings": self._t(state, "basic_chat", t)}

        if self.llm_service.enabled:
            reply, tokens = await self.llm_service.generate_final_response(
                message=state["message"], route="basic",
                context="", history=state.get("history", []),
            )
            return {"reply": reply or "I'm here to help with banking policies, data lookups, and account actions.",
                    "source": "llm", "llm_tokens": state.get("llm_tokens", 0) + tokens,
                    "steps": self._step(state, "compose_basic_reply"),
                    "node_timings": self._t(state, "basic_chat", t)}

        return {"reply": (
                    "Hi! I'm OpsAgent AI.\n\n"
                    "• **Look up data** — e.g. \"Show me all customers\"\n"
                    "• **Search policies** — e.g. \"What is the KYC policy?\"\n"
                    "• **Account actions** — e.g. \"Freeze account 123\" (requires approval)"
                ),
                "source": "agent",
                "steps": self._step(state, "compose_basic_reply"),
                "node_timings": self._t(state, "basic_chat", t)}

    async def _synthesize_reply(self, state: AgentGraphState) -> AgentGraphState:
        t = time.perf_counter()
        if state.get("reply"):
            return {"steps": self._step(state, "synthesize_passthrough"),
                    "node_timings": self._t(state, "synthesize_reply", t)}

        context = state.get("context", "")

        # For multi-intent: build a combined prompt mentioning all intents
        intents = state.get("intents", [])
        if len(intents) > 1:
            intent_note = f"The user asked about {len(intents)} topics: " + "; ".join(intents) + "\n\n"
            context = intent_note + context

        if self.llm_service.enabled and context:
            text, tokens = await self.llm_service.generate_final_response(
                message=self._query(state), route=state.get("route", "basic"),
                context=context, history=state.get("history", []),
            )
            if text:
                return {"reply": text,
                        "llm_tokens": state.get("llm_tokens", 0) + tokens,
                        "steps": self._step(state, "llm_synthesize_reply"),
                        "node_timings": self._t(state, "synthesize_reply", t)}

        return {"reply": context or "I wasn't able to find a relevant answer. Try rephrasing.",
                "steps": self._step(state, "fallback_synthesize_reply"),
                "node_timings": self._t(state, "synthesize_reply", t)}

    async def _check_grounding(self, state: AgentGraphState) -> AgentGraphState:
        t = time.perf_counter()
        if state.get("route") != "retrieval" or not state.get("context"):
            return {"grounding_passed": True,
                    "steps": self._step(state, "grounding_skipped"),
                    "node_timings": self._t(state, "check_grounding", t)}

        grounded, reason = await self.llm_service.check_grounding(
            question=self._query(state),
            answer=state.get("reply", ""),
            context=state.get("context", ""),
        )
        if not grounded:
            logger.warning("Grounding FAILED session=%s: %s",
                           state.get("session_id", "?"), reason)
            return {
                "reply": (
                    state.get("reply", "") +
                    "\n\n*Note: parts of this answer may not be fully supported by the available "
                    "policy documents. Please verify with your compliance team.*"
                ),
                "grounding_passed": False,
                "steps": self._step(state, "grounding_failed"),
                "node_timings": self._t(state, "check_grounding", t),
            }
        return {"grounding_passed": True,
                "steps": self._step(state, "grounding_passed"),
                "node_timings": self._t(state, "check_grounding", t)}

    async def _block_request(self, state: AgentGraphState) -> AgentGraphState:
        t = time.perf_counter()
        return {"reply": f"Sorry, I can't process that request. {state['guardrail'].reason}",
                "route": "blocked", "source": "guardrail",
                "steps": self._step(state, "block_request"),
                "node_timings": self._t(state, "block_request", t)}

    async def _finalize(self, state: AgentGraphState) -> AgentGraphState:
        t = time.perf_counter()
        return {"source": state.get("source", "agent"),
                "steps": self._step(state, "finalize"),
                "node_timings": self._t(state, "finalize", t)}

    # ── Public entry point ────────────────────────────────────────────────────

    async def reply(
        self,
        message: str,
        session_id: str | None,
        username: str = "anonymous",
        user_scopes: list[str] | None = None,
    ) -> AgentChatResponse:
        trace_id, started_at = self.observability_service.start_trace()
        set_trace_id(trace_id)
        sid = await self.memory_service.get_or_create_session_id(session_id)

        # ── Cache check — skip full pipeline for repeated questions ──────────
        # Action route is never cached (side-effects, approval IDs must be unique).
        # Tool route uses short TTL (live data changes).
        if self.response_cache:
            cached = await self.response_cache.get(
                message=message, user_scopes=list(user_scopes or [])
            )
            if cached:
                logger.debug("ResponseCache HIT for message %r", message[:60])
                await self.memory_service.add_user_message(sid, message)
                await self.memory_service.add_agent_message(sid, cached["reply"])
                return AgentChatResponse(
                    **{**cached, "session_id": sid,
                       "trace_id": trace_id,
                       "memory_size": await self.memory_service.get_memory_size(sid),
                       "duration_ms": self.observability_service.elapsed_ms(started_at)}
                )

        await self.memory_service.add_user_message(sid, message)

        cfg: dict[str, Any] = {
            "run_name": f"opsagent-{sid[:8]}",
            "tags": ["opsagent"],
            "metadata": {"session_id": sid, "username": username, "trace_id": trace_id},
        }
        if self.checkpointer is not None:
            cfg["configurable"] = {"thread_id": sid}

        state = await self.graph.ainvoke(
            {
                "trace_id":         trace_id,
                "started_at":       started_at,
                "node_timings":     {},
                "llm_tokens":       0,
                "message":          message,
                "rewritten_query":  "",
                "intents":          [],
                "intent_index":     0,
                "intent_contexts":  [],
                "session_id":       sid,
                "username":         username,
                "user_scopes":      list(user_scopes or []),
                "reply":            "",
                "grounding_passed": True,
                "react_step":       0,
                "react_scratchpad": [],
                "react_done":       False,
                "steps":            [WorkflowStep(name="receive_request", status="completed")],
            },
            config=cfg or None,
        )

        reply      = state.get("reply") or "Something went wrong. Please try again."
        route      = state.get("route", "basic")
        confidence = state.get("route_confidence", 1.0)
        source     = state.get("source", "agent")
        tokens     = state.get("llm_tokens", 0)
        timings    = state.get("node_timings", {})
        grounded   = state.get("grounding_passed", True)
        rewritten  = state.get("rewritten_query", "")
        intents    = state.get("intents", [])
        guardrail: GuardrailDecision = state.get("guardrail") or GuardrailDecision(
            allowed=True, reason="unknown", category="unknown"
        )

        await self.memory_service.add_agent_message(sid, reply)

        # ── Cache write — store result for future identical requests ─────────
        # Never cache: action route (approval IDs unique), blocked requests,
        # clarifications (user-specific), or error responses.
        if (self.response_cache
                and route not in ("action", "blocked", "clarify")
                and source not in ("approval-pending", "guardrail", "clarification")
                and guardrail.allowed
                and reply != "Something went wrong. Please try again."):
            cache_payload = {
                "reply":            reply,
                "source":           source,
                "route":            route,
                "route_confidence": confidence,
                "grounding_passed": grounded,
                "rewritten_query":  rewritten,
                "intents":          intents,
                "llm_enabled":      self.llm_service.enabled,
                "provider":         self.llm_service.provider_name,
                "model":            self.llm_service.model_name,
                "guardrail":        guardrail.model_dump(),
                "steps":            [s.model_dump() for s in state.get("steps", [])],
                "duration_ms":      0,
                "memory_size":      0,
            }
            asyncio.create_task(
                self.response_cache.set(
                    message=message,
                    value=cache_payload,
                    route=route,
                    user_scopes=list(user_scopes or []),
                )
            )

        # asyncio.shield() protects the trace coroutine from cancellation on
        # SIGTERM so the record is not lost when the worker shuts down mid-request.
        asyncio.create_task(
            asyncio.shield(
                self.observability_service.record_trace(
                    trace_id=trace_id, session_id=sid, username=username,
                    message=message, route=route, source=source,
                    guardrail_category=guardrail.category,
                    guardrail_allowed=guardrail.allowed,
                    started_at=started_at, llm_tokens_used=tokens,
                    per_node_latency=timings,
                )
            )
        )

        # Calculate estimated cost for this request
        cost_usd = 0.0
        if tokens and self.llm_service.provider_name and self.llm_service.model_name:
            cost_usd = calculate_llm_cost(
                provider=self.llm_service.provider_name,
                model=self.llm_service.model_name,
                input_tokens=tokens,
            )

        if self.metrics is not None:
            dur = time.perf_counter() - started_at
            self.metrics.record_request(route=route, duration_s=dur)
            if not guardrail.allowed:
                self.metrics.record_guardrail_block(category=guardrail.category)
            if tokens and self.llm_service.provider_name:
                self.metrics.record_llm_tokens(provider=self.llm_service.provider_name, tokens=tokens)
            if source in ("tool-error", "guardrail"):
                self.metrics.record_error(route=route, error_type=source)
            if cost_usd > 0 and self.llm_service.provider_name:
                self.metrics.record_llm_cost(
                    provider=self.llm_service.provider_name,
                    route=route,
                    cost_usd=cost_usd,
                )

        return AgentChatResponse(
            reply=reply, source=source, route=route,
            route_confidence=confidence, trace_id=trace_id, session_id=sid,
            memory_size=await self.memory_service.get_memory_size(sid),
            llm_enabled=self.llm_service.enabled,
            provider=self.llm_service.provider_name,
            model=self.llm_service.model_name,
            guardrail=guardrail, steps=state.get("steps", []),
            duration_ms=self.observability_service.elapsed_ms(started_at),
            grounding_passed=grounded,
            rewritten_query=rewritten,
            intents=intents,
            cost_usd=cost_usd,
        )
