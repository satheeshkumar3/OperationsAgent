from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse

load_dotenv()

import json
import logging
import os

logger = logging.getLogger(__name__)

from app.approval.factory import build_approval_store
from app.rag.context import build_context
from app.approval.service import ApprovalService
from app.config import load_settings
from app.exception_handlers import register_exception_handlers
from app.llm.provider_factory import create_llm_provider
from app.mcp.customer_lookup_mcp_tool import CustomerLookupMcpTool
from app.mcp.knowledge_search_mcp_tool import KnowledgeSearchMcpTool
from app.mcp.local_mcp_server import LocalMcpServer
from app.mcp.opsagent_mcp_server import build_mcp_server
from app.models import (
    AgentChatResponse,
    ChatRequest,
    McpToolCallRequest,
    McpToolCallResponse,
    McpToolDescriptor,
    TraceRecord,
    UserRecord,
)
from app.observability import AgentMetrics, configure_logging
from app.observability.trace_store import PostgresTraceStore
from app.persistence.bundle import build_persistence_bundle
from app.rag.embedding.factory import create_embedding_provider
from app.rag.ingestion import KnowledgeIngestionService
from app.rag.metadata_service import DocumentMetadataService
from app.rag.retriever import VectorRetriever
from app.rag.vector_store.pg_vector import PgVectorStore
from app.routers.approvals import router as approvals_router
from app.routers.auth import router as auth_router
from app.routers.evals import router as evals_router
from app.routers.gdpr import router as gdpr_router
from app.routers.knowledge import router as knowledge_router
from app.routers.feedback import router as feedback_router
from app.routers.prompts import router as prompts_router
from app.routers.security import router as security_router
from app.routers.sessions import router as sessions_router
from app.routers.sso import router as sso_router
from app.routers.tenants import router as tenants_router
from app.middleware.tenant import TenantMiddleware
from app.security.rate_limiter import check_chat_rate_limit, configure_redis as configure_rate_limiter_redis
from app.services.prompt_store import PromptStore
from app.services.sso.oidc_service import build_oidc_providers
from app.services.sso.saml_service import SamlService
from app.security.dependencies import require_scopes
from app.security.scopes import ADMIN, CHAT_BASIC, TOOL_CUSTOMER_LOOKUP
from app.services.auth_service import AuthService
from app.services.backend_client import BackendClient
from app.services.checkpointer_factory import open_checkpointer
from app.services.gdpr_service import GdprService
from app.services.guardrail_service import GuardrailService
from app.services.langgraph_agent_service import LangGraphAgentService
from app.services.llm_service import LlmService
from app.services.mcp_service import McpService
from app.services.memory.factory import build_memory_service
from app.services.observability_service import ObservabilityService
from app.services.response_cache import ResponseCache
from app.services.retention_service import RetentionService
from app.services.tenant.store import TenantStore
from app.services.retrieval_chat_service import RetrievalChatService
from app.services.tool_calling_service import ToolCallingService
from app.services.tool_registry import ToolRegistry
from app.services.tool_selector import ToolSelector
from app.services.users.factory import build_user_store
from app.services.workflow_router import WorkflowRouter
from app.tools.account_lookup_tool import AccountLookupTool
from app.tools.create_dispute_tool import CreateDisputeTool
from app.tools.customer_lookup_tool import CustomerLookupTool
from app.tools.customer_search_tool import CustomerSearchTool
from app.tools.flag_review_tool import FlagForReviewTool
from app.tools.freeze_account_tool import FreezeAccountTool
from app.tools.knowledge_search_tool import KnowledgeSearchTool
from app.tools.transaction_lookup_tool import TransactionLookupTool
from app.tools.unfreeze_account_tool import UnfreezeAccountTool
from app.tools.update_kyc_status_tool import UpdateKycStatusTool
from app.services.notification_service import NotificationService

_KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge"


def _configure_langsmith(settings) -> None:
    if not settings.langsmith_tracing:
        return
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_API_KEY", settings.langsmith_api_key)
    os.environ.setdefault("LANGCHAIN_PROJECT", settings.langsmith_project)
    os.environ.setdefault("LANGCHAIN_ENDPOINT", settings.langsmith_endpoint)
    import logging
    logging.getLogger(__name__).info(
        "LangSmith tracing enabled — project: %s", settings.langsmith_project
    )


def create_app() -> FastAPI:
    settings = load_settings()

    configure_logging(level=settings.log_level, fmt=settings.log_format)

    _configure_langsmith(settings)

    agent_metrics = AgentMetrics(enabled=settings.metrics_enabled)

    backend_client = BackendClient(
        base_url=settings.java_backend_base_url,
        timeout_seconds=settings.backend_timeout_seconds,
        api_key=settings.backend_api_key,
    )
    guardrail_service = GuardrailService(
        block_confidence=settings.guardrail_llm_block_confidence,
        soft_confidence=settings.guardrail_llm_soft_confidence,
        violation_window=settings.guardrail_violation_window_seconds,
        violation_threshold=settings.guardrail_violation_threshold,
    )

    # Primary LLM provider
    primary_provider = create_llm_provider(settings)

    # Optional fallback LLM provider (transparent failover on LlmUnavailableError)
    fallback_provider = None
    if settings.fallback_llm_provider and settings.fallback_llm_api_key and settings.fallback_llm_model:
        try:
            from app.llm.provider_factory import _build_provider
            fallback_provider = _build_provider(
                provider=settings.fallback_llm_provider,
                api_key=settings.fallback_llm_api_key,
                model=settings.fallback_llm_model,
                base_url=settings.fallback_llm_base_url,
                timeout=settings.backend_timeout_seconds,
                anthropic_version=settings.anthropic_version,
            )
            from app.llm.fallback_provider import FallbackLlmProvider
            primary_provider = FallbackLlmProvider(primary_provider, fallback_provider)
            import logging as _log
            _log.getLogger(__name__).info(
                "LLM failover configured: primary=%s fallback=%s/%s",
                settings.llm_provider, settings.fallback_llm_provider, settings.fallback_llm_model,
            )
        except Exception as exc:
            import logging as _log
            _log.getLogger(__name__).warning("Fallback LLM setup failed (%s) — running without failover", exc)

    llm_service = LlmService(
        provider=primary_provider,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    guardrail_service.set_llm_service(llm_service)
    tool_selector = ToolSelector()

    freeze_tool      = FreezeAccountTool(backend_client)
    unfreeze_tool    = UnfreezeAccountTool(backend_client)
    flag_tool        = FlagForReviewTool(backend_client)
    dispute_tool     = CreateDisputeTool(backend_client)
    kyc_tool         = UpdateKycStatusTool(backend_client)
    action_tool_registry = {
        freeze_tool.action_name:   freeze_tool,
        unfreeze_tool.action_name: unfreeze_tool,
        flag_tool.action_name:     flag_tool,
        dispute_tool.action_name:  dispute_tool,
        kyc_tool.action_name:      kyc_tool,
    }

    oidc_providers = build_oidc_providers(
        redirect_base_url=settings.oidc_redirect_base_url,
        microsoft_client_id=settings.oidc_microsoft_client_id,
        microsoft_client_secret=settings.oidc_microsoft_client_secret,
        microsoft_tenant_id=settings.oidc_microsoft_tenant_id,
        google_client_id=settings.oidc_google_client_id,
        google_client_secret=settings.oidc_google_client_secret,
    )

    saml_service = SamlService(
        sp_entity_id=settings.saml_sp_entity_id,
        sp_acs_url=settings.saml_sp_acs_url,
        idp_metadata_url=settings.saml_idp_metadata_url,
        idp_cert=settings.saml_idp_cert,
        group_attribute=settings.saml_group_attribute,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            stack.push_async_callback(backend_client.aclose)
            stack.push_async_callback(llm_service.aclose)

            if saml_service.enabled:
                await saml_service.initialize()

            persistence = await build_persistence_bundle(settings)
            stack.push_async_callback(persistence.aclose)

            # Prompt management — load DB overrides, wire into LlmService
            prompt_store = PromptStore(persistence.engine)
            await prompt_store.initialize()
            llm_service._prompt_store = prompt_store

            # Wire DB engine into guardrail for audit log + dynamic blocklist
            guardrail_service.set_engine(persistence.engine)
            await guardrail_service.initialize()

            # Response cache — Redis-backed with local LRU fallback
            response_cache = ResponseCache(
                redis_url=settings.redis_url,
                enabled=settings.response_cache_enabled,
            )
            await response_cache.initialize()
            stack.push_async_callback(response_cache.aclose)

            # DB retention — purge old rows daily, run once on startup
            retention_service = RetentionService(
                engine=persistence.engine,
                traces_days=settings.retention_traces_days,
                turns_days=settings.retention_turns_days,
                security_days=settings.retention_security_days,
                approval_days=settings.retention_approval_days,
            )
            await retention_service.start()
            stack.push_async_callback(retention_service.stop)

            # Wire Redis into rate limiter for multi-worker safety
            if response_cache._redis_ok and response_cache._redis:
                configure_rate_limiter_redis(response_cache._redis)
                logger.info("Rate limiter: using Redis backend")

            # GDPR service for right-to-erasure (Article 17)
            gdpr_service = GdprService(
                engine=persistence.engine,
                retention_days=settings.retention_gdpr_days,
                data_residency_region=settings.data_residency_region,
            )
            await gdpr_service.create_schema()
            app.state.gdpr_service = gdpr_service

            memory_service = build_memory_service(persistence)
            user_store     = build_user_store(persistence)
            tenant_store   = TenantStore(persistence.engine)
            auth_service   = AuthService(user_store, settings, tenant_store=tenant_store)
            await auth_service.ensure_bootstrap_admin()

            checkpointer = await stack.enter_async_context(open_checkpointer(settings))

            embedding_provider = create_embedding_provider(settings)
            stack.push_async_callback(embedding_provider.aclose)
            vector_store = PgVectorStore(
                engine=persistence.engine,
                dimensions=settings.embedding_dimensions,
            )
            await vector_store.initialize()

            metadata_service = DocumentMetadataService(llm_service=llm_service)

            ingestion_service = KnowledgeIngestionService(
                knowledge_dir=_KNOWLEDGE_DIR,
                embedding_provider=embedding_provider,
                vector_store=vector_store,
                metadata_service=metadata_service,
            )
            await ingestion_service.ingest_all()

            # Reranker — BGE cross-encoder by default, LLM fallback, or disabled
            from app.rag.reranker.factory import create_reranker
            reranker = create_reranker(settings, llm_service=llm_service)

            vector_retriever = VectorRetriever(
                embedding_provider=embedding_provider,
                vector_store=vector_store,
                llm_service=llm_service,   # enables HyDE expansion
                reranker=reranker,         # BGE cross-encoder reranker
            )

            notification_service = NotificationService()

            approval_store   = build_approval_store(persistence)
            approval_service = ApprovalService(
                store=approval_store,
                action_registry=action_tool_registry,
                notification_service=notification_service,
            )

            trace_store = PostgresTraceStore(persistence.engine)
            await trace_store.initialize()
            observability_service = ObservabilityService(
                trace_store=trace_store,
                trace_limit=settings.trace_limit,
            )

            retrieval_chat_service = RetrievalChatService(
                vector_retriever=vector_retriever,
                llm_service=llm_service,
                vector_store=vector_store,   # enables summary-augmented context + pre-filter
            )
            tool_registry = ToolRegistry([
                CustomerLookupTool(backend_client),
                CustomerSearchTool(backend_client),
                AccountLookupTool(backend_client),
                TransactionLookupTool(backend_client),
                KnowledgeSearchTool(vector_retriever=vector_retriever),
            ])
            tool_calling_service = ToolCallingService(tool_selector, tool_registry)
            mcp_server           = LocalMcpServer([
                CustomerLookupMcpTool(backend_client),
                KnowledgeSearchMcpTool(vector_retriever=vector_retriever),
            ])

            agent = LangGraphAgentService(
                retrieval_chat_service=retrieval_chat_service,
                tool_calling_service=tool_calling_service,
                memory_service=memory_service,
                guardrail_service=guardrail_service,
                observability_service=observability_service,
                workflow_router=WorkflowRouter(),
                llm_service=llm_service,
                checkpointer=checkpointer,
                approval_service=approval_service,
                action_tool_registry=action_tool_registry,
                agent_metrics=agent_metrics,
                response_cache=response_cache,
            )

            app.state.settings              = settings
            app.state.persistence           = persistence
            app.state.user_store            = user_store
            app.state.auth_service          = auth_service
            app.state.agent                 = agent
            app.state.llm_service           = llm_service
            app.state.guardrail_service     = guardrail_service
            app.state.vector_retriever      = vector_retriever
            app.state.observability_service = observability_service
            app.state.agent_metrics         = agent_metrics
            mcp_server_real, sse_transport = build_mcp_server(
                backend_client=backend_client,
                vector_retriever=vector_retriever,
            )

            app.state.mcp_service           = McpService(mcp_server)
            app.state.mcp_server            = mcp_server_real
            app.state.sse_transport         = sse_transport
            app.state.approval_service      = approval_service
            app.state.knowledge_dir              = _KNOWLEDGE_DIR
            app.state.ingestion_service          = ingestion_service
            app.state.vector_store               = vector_store
            app.state.knowledge_upload_max_bytes = settings.knowledge_upload_max_bytes
            app.state.oidc_providers             = oidc_providers
            app.state.saml_service               = saml_service
            app.state.prompt_store               = prompt_store
            app.state.guardrail_service          = guardrail_service
            app.state.response_cache             = response_cache
            app.state.tenant_store               = tenant_store
            yield

    app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
    register_exception_handlers(app)

    # TenantMiddleware — propagates tenant_id from request.state to downstream services
    app.add_middleware(TenantMiddleware)
    app.include_router(auth_router)
    app.include_router(sso_router)
    app.include_router(approvals_router)
    app.include_router(evals_router)
    app.include_router(feedback_router)
    app.include_router(gdpr_router)
    app.include_router(knowledge_router)
    app.include_router(prompts_router)
    app.include_router(security_router)
    app.include_router(sessions_router)
    app.include_router(tenants_router)

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        db_status = "DOWN"
        try:
            from sqlalchemy import text as sql_text
            async with request.app.state.persistence.engine.connect() as conn:
                await conn.execute(sql_text("SELECT 1"))
            db_status = "UP"
        except Exception:
            pass
        overall = "UP" if db_status == "UP" else "DOWN"
        return JSONResponse(
            status_code=status.HTTP_200_OK if overall == "UP" else status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status":                    overall,
                "service":                   settings.package_name,
                "version":                   settings.app_version,
                "db":                        db_status,
                "llm":                       settings.llm_provider,
                "embeddings":                settings.embedding_provider,
                "vector_store":              "pgvector",
                "knowledge_upload_max_bytes": settings.knowledge_upload_max_bytes,
                "backend_circuit":           backend_client.circuit_state,
            },
        )

    @app.post("/api/v1/chat/agent", response_model=AgentChatResponse)
    async def agent_chat(
        request: ChatRequest,
        req: Request,
        user: UserRecord = Depends(require_scopes(CHAT_BASIC)),
    ) -> AgentChatResponse:
        await check_chat_rate_limit(req, user.username)
        agent: LangGraphAgentService = app.state.agent
        return await agent.reply(
            request.message,
            request.session_id,
            username=user.username,
            user_scopes=user.scopes,
        )

    @app.post("/api/v1/chat/stream")
    async def stream_chat(
        request: ChatRequest,
        req: Request,
        user: UserRecord = Depends(require_scopes(CHAT_BASIC)),
    ) -> StreamingResponse:
        """Stream a RAG answer token-by-token over SSE.

        Each event is a JSON object on a ``data:`` line:
          - ``{"token": "..."}``          — one text fragment from the LLM
          - ``{"done": true, ...}``        — final event with source and documents
          - ``{"error": "..."}``           — guardrail block or retrieval failure
        """
        await check_chat_rate_limit(req, user.username)
        _guardrail_service = req.app.state.guardrail_service
        _vector_retriever  = req.app.state.vector_retriever
        _llm_service       = req.app.state.llm_service

        async def event_stream():
            # 1. Guardrail
            guardrail = _guardrail_service.evaluate(request.message)
            if not guardrail.allowed:
                yield f"data: {json.dumps({'error': guardrail.reason})}\n\n"
                return

            # 2. Retrieve
            try:
                matches = await _vector_retriever.retrieve(request.message)
            except Exception as exc:
                yield f"data: {json.dumps({'error': f'Retrieval failed: {exc}'})}\n\n"
                return

            if not matches:
                no_match = (
                    "I couldn't find anything relevant in the knowledge base for your question. "
                    "Try rephrasing it, or upload a relevant document from the Knowledge page."
                )
                yield f"data: {json.dumps({'token': no_match})}\n\n"
                yield f"data: {json.dumps({'done': True, 'source': 'knowledge-base', 'documents': []})}\n\n"
                return

            # 3. Build context within budget
            context, documents = build_context(matches)

            # 4. Stream — fall back to single-chunk yield when LLM is disabled
            try:
                async for token in _llm_service.stream_rag_reply(request.message, context):
                    yield f"data: {json.dumps({'token': token})}\n\n"
                source = "knowledge-base+llm" if _llm_service.enabled else "knowledge-base"
            except Exception as exc:
                # LLM failed mid-stream — send what we have and close gracefully
                yield f"data: {json.dumps({'error': f'LLM error: {exc}'})}\n\n"
                return

            yield f"data: {json.dumps({'done': True, 'source': source, 'documents': documents})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.get("/api/v1/mcp/tools", response_model=list[McpToolDescriptor])
    async def list_mcp_tools(
        _user: UserRecord = Depends(require_scopes(TOOL_CUSTOMER_LOOKUP)),
    ) -> list[McpToolDescriptor]:
        return app.state.mcp_service.list_tools()

    @app.post("/api/v1/mcp/call", response_model=McpToolCallResponse)
    async def call_mcp_tool(
        request: McpToolCallRequest,
        _user: UserRecord = Depends(require_scopes(TOOL_CUSTOMER_LOOKUP)),
    ) -> McpToolCallResponse:
        return await app.state.mcp_service.call_tool(request)

    @app.get("/mcp/sse", include_in_schema=False)
    async def mcp_sse(request: Request) -> None:
        sse = request.app.state.sse_transport
        mcp_srv = request.app.state.mcp_server
        async with sse.connect_sse(
            request.scope, request.receive, request._send
        ) as streams:
            await mcp_srv.run(
                streams[0],
                streams[1],
                mcp_srv.create_initialization_options(),
            )

    @app.post("/mcp/messages", include_in_schema=False)
    async def mcp_messages(request: Request) -> None:
        sse = request.app.state.sse_transport
        await sse.handle_post_message(
            request.scope, request.receive, request._send
        )

    @app.get("/api/v1/observability/traces", response_model=list[TraceRecord])
    async def list_traces(
        _user: UserRecord = Depends(require_scopes(ADMIN)),
    ) -> list[TraceRecord]:
        return await app.state.observability_service.list_traces()

    if settings.metrics_enabled:
        @app.get("/metrics", include_in_schema=False)
        async def prometheus_metrics() -> Response:
            body, content_type = app.state.agent_metrics.prometheus_output()
            return Response(content=body, media_type=content_type)

    return app


app = create_app()
