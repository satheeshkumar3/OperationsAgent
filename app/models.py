from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    reply: str
    source: str


class RetrievalChatResponse(BaseModel):
    reply: str
    source: str
    documents: list[str]


class ToolCallResponse(BaseModel):
    reply: str
    source: str
    tool_name: str | None


class McpToolDescriptor(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]          # JSON Schema object


class McpToolCallRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class McpToolCallResponse(BaseModel):
    tool_name: str
    content: str
    source: str


class GuardrailDecision(BaseModel):
    allowed: bool
    reason: str
    category: str
    flagged: bool = False    # True = medium confidence concern, allowed but logged for review
    layer: str = "keyword"   # keyword | pii-regex | llm | pattern-detection


class WorkflowStep(BaseModel):
    name: str
    status: str


class TraceRecord(BaseModel):
    """Phase 6: extended with per-request metadata."""
    trace_id: str
    session_id: str
    username: str = "anonymous"
    message: str
    route: str
    source: str
    guardrail_category: str
    duration_ms: int
    llm_tokens_used: int = 0
    per_node_latency: dict[str, int] = Field(default_factory=dict)
    guardrail_allowed: bool = True


class AgentChatResponse(BaseModel):
    reply: str
    source: str
    route: str
    route_confidence: float = 1.0
    trace_id: str
    session_id: str
    memory_size: int
    llm_enabled: bool
    provider: str | None
    model: str | None
    guardrail: GuardrailDecision
    steps: list[WorkflowStep]
    duration_ms: int = 0
    grounding_passed: bool = True       # False = answer may contain unsupported claims
    rewritten_query: str = ""           # Pronoun-resolved query used for retrieval/tool
    intents: list[str] = Field(default_factory=list)  # Sub-intents detected (multi-intent)
    cost_usd: float = 0.0               # Estimated LLM cost for this request in USD


class ConversationTurn(BaseModel):
    role: str
    message: str


class CustomerSummary(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: int
    full_name: str = Field(alias="fullName")
    email: str
    status: str
    kyc_status: str = Field(alias="kycStatus", default="PENDING")


class UserRecord(BaseModel):
    username:  str
    password_hash: str
    scopes:    list[str] = Field(default_factory=list)
    is_active: bool = True
    tenant_id: str = "00000000-0000-0000-0000-000000000001"


class UserPublic(BaseModel):
    username: str
    scopes: list[str]
    is_active: bool


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=8, max_length=128)
    role: str = Field(default="agent_user")


class LoginRequest(BaseModel):
    username: str
    password: str
    tenant:   str = "default"   # tenant slug — "default" for single-tenant backward compat


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int = 3600
    scopes: list[str] = Field(default_factory=list)
