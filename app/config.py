import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    package_name: str
    app_name: str
    app_version: str
    java_backend_base_url: str
    backend_timeout_seconds: float
    backend_api_key: str
    trace_limit: int
    llm_provider: str
    llm_api_key: str
    llm_model: str
    llm_base_url: str
    anthropic_version: str
    llm_temperature: float
    llm_max_tokens: int
    database_url: str
    jwt_secret: str
    jwt_algorithm: str
    access_token_expires_minutes: int
    bootstrap_admin_username: str
    bootstrap_admin_password: str
    embedding_provider: str   # openai | gemini | local
    embedding_model: str      # e.g. text-embedding-3-small | gemini-embedding-001 | BAAI/bge-m3
    embedding_dimensions: int # 1536 (OpenAI) | 3072 (Gemini) | 1024 (bge-m3) | 384 (MiniLM)
    embedding_device: str     # cuda | cpu | auto (for local provider only)
    embedding_cache_size: int # LRU cache slots for query embeddings (0 = disabled)
    gemini_api_key: str       # Google AI Studio key (required when EMBEDDING_PROVIDER=gemini)
    reranker_type: str        # bge | llm | none  (default: bge)
    reranker_model: str       # HuggingFace model name (default: BAAI/bge-reranker-v2-m3)
    reranker_batch_size: int  # inference batch size (default: 32)
    reranker_device: str      # cuda | cpu | auto  (auto = use CUDA if available)
    redis_url: str                         # e.g. redis://:password@redis:6379/0
    response_cache_enabled: bool           # enable query+LLM response cache
    retention_traces_days: int      # purge agent_traces older than N days (default 90)
    retention_turns_days: int       # purge conversation_turns older than N days (default 180)
    retention_security_days: int    # purge security_events older than N days (default 365)
    retention_approval_days: int    # purge completed approvals older than N days (default 730)
    fallback_llm_provider: str             # secondary provider (openai-compatible|openai|anthropic|"")
    fallback_llm_api_key: str             # API key for fallback provider
    fallback_llm_model: str               # model name for fallback
    fallback_llm_base_url: str            # base URL for fallback (openai-compatible only)
    guardrail_llm_block_confidence: float   # LLM confidence ≥ this → hard block (default 0.80)
    guardrail_llm_soft_confidence: float    # LLM confidence ≥ this → flag but allow (default 0.50)
    guardrail_violation_window_seconds: int # window to count per-user violations (default 300s)
    guardrail_violation_threshold: int      # violations in window before temp ban (default 5)
    log_level: str            # DEBUG | INFO | WARNING | ERROR
    log_format: str           # json | text
    metrics_enabled: bool     # expose /metrics endpoint
    knowledge_upload_max_bytes: int  # max .txt upload size in bytes (default 1 MB)
    langsmith_tracing: bool   # enable LangSmith tracing
    langsmith_api_key: str    # LANGSMITH_API_KEY or LANGCHAIN_API_KEY
    langsmith_project: str    # project name shown in LangSmith UI
    langsmith_endpoint: str   # defaults to https://api.smith.langchain.com
    # SSO — OIDC
    oidc_redirect_base_url: str   # e.g. https://opsagent.yourbank.com (no trailing slash)
    oidc_microsoft_client_id: str
    oidc_microsoft_client_secret: str
    oidc_microsoft_tenant_id: str  # tenant UUID or "common" for multi-tenant
    oidc_google_client_id: str
    oidc_google_client_secret: str
    # JSON map of IdP group name → role: '{"BankAdmins":"admin","BankAgents":"agent_user"}'
    oidc_group_role_map: str
    # SSO — SAML
    saml_idp_metadata_url: str   # URL to IdP metadata XML (Okta/Azure AD federation metadata)
    saml_sp_entity_id: str       # your app's entity ID URI
    saml_sp_acs_url: str         # assertion consumer service URL
    saml_idp_cert: str           # IdP signing certificate (PEM body, no headers)
    saml_group_attribute: str    # SAML attribute name that carries group membership
    saml_group_role_map: str     # same JSON format as oidc_group_role_map
    # GDPR & Compliance
    gdpr_enabled: bool           # enable right-to-erasure endpoints
    encryption_at_rest_key: str  # 32-char key for encryption (base64 or plaintext)
    data_residency_region: str   # compliance region (eu, us, etc.) — advisory only
    retention_gdpr_days: int     # keep user data for N days after erasure request

    @property
    def database_url_sync(self) -> str:
        url = self.database_url
        if url.startswith("postgresql+asyncpg://"):
            return "postgresql://" + url[len("postgresql+asyncpg://"):]
        if url.startswith("postgres+asyncpg://"):
            return "postgresql://" + url[len("postgres+asyncpg://"):]
        return url

    @property
    def persistence_enabled(self) -> bool:
        return bool(self.database_url and self.database_url.strip())


def load_settings() -> Settings:
    settings = Settings(
        package_name=os.getenv("PACKAGE_NAME", "opsagent-python-agent"),
        app_name=os.getenv("APP_NAME", "OpsAgent Python Agent"),
        app_version=os.getenv("APP_VERSION", "0.0.1"),
        java_backend_base_url=os.getenv("JAVA_BACKEND_BASE_URL", "http://localhost:8080").rstrip("/"),
        backend_timeout_seconds=float(os.getenv("BACKEND_TIMEOUT_SECONDS", "10")),
        backend_api_key=os.getenv("BACKEND_API_KEY", ""),
        trace_limit=int(os.getenv("TRACE_LIMIT", "100")),
        llm_provider=os.getenv("LLM_PROVIDER", "openai"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", ""),
        llm_base_url=os.getenv("LLM_BASE_URL", ""),
        anthropic_version=os.getenv("ANTHROPIC_VERSION", "2023-06-01"),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "400")),
        database_url=os.getenv("DATABASE_URL", "").strip(),
        jwt_secret=os.getenv("JWT_SECRET", "").strip(),
        jwt_algorithm=os.getenv("JWT_ALGORITHM", "HS256"),
        access_token_expires_minutes=int(os.getenv("ACCESS_TOKEN_EXPIRES_MINUTES", "60")),
        bootstrap_admin_username=os.getenv("BOOTSTRAP_ADMIN_USERNAME", "").strip(),
        bootstrap_admin_password=os.getenv("BOOTSTRAP_ADMIN_PASSWORD", ""),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip(),
        embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "1536")),
        embedding_device=os.getenv("EMBEDDING_DEVICE", "auto").strip().lower(),
        embedding_cache_size=int(os.getenv("EMBEDDING_CACHE_SIZE", "512")),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        reranker_type=os.getenv("RERANKER_TYPE", "llm").strip().lower(),
        reranker_model=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3").strip(),
        reranker_batch_size=int(os.getenv("RERANKER_BATCH_SIZE", "32")),
        reranker_device=os.getenv("RERANKER_DEVICE", "auto").strip().lower(),
        redis_url=os.getenv("REDIS_URL", "").strip(),
        response_cache_enabled=os.getenv("RESPONSE_CACHE_ENABLED", "true").lower() in ("1", "true", "yes"),
        retention_traces_days=int(os.getenv("RETENTION_TRACES_DAYS", "90")),
        retention_turns_days=int(os.getenv("RETENTION_TURNS_DAYS", "180")),
        retention_security_days=int(os.getenv("RETENTION_SECURITY_DAYS", "365")),
        retention_approval_days=int(os.getenv("RETENTION_APPROVAL_DAYS", "730")),
        fallback_llm_provider=os.getenv("FALLBACK_LLM_PROVIDER", "").strip().lower(),
        fallback_llm_api_key=os.getenv("FALLBACK_LLM_API_KEY", "").strip(),
        fallback_llm_model=os.getenv("FALLBACK_LLM_MODEL", "").strip(),
        fallback_llm_base_url=os.getenv("FALLBACK_LLM_BASE_URL", "").strip(),
        guardrail_llm_block_confidence=float(os.getenv("GUARDRAIL_LLM_BLOCK_CONFIDENCE", "0.80")),
        guardrail_llm_soft_confidence=float(os.getenv("GUARDRAIL_LLM_SOFT_CONFIDENCE", "0.50")),
        guardrail_violation_window_seconds=int(os.getenv("GUARDRAIL_VIOLATION_WINDOW_SECONDS", "300")),
        guardrail_violation_threshold=int(os.getenv("GUARDRAIL_VIOLATION_THRESHOLD", "5")),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        log_format=os.getenv("LOG_FORMAT", "json").strip().lower(),
        metrics_enabled=os.getenv("METRICS_ENABLED", "true").lower() in ("1", "true", "yes"),
        knowledge_upload_max_bytes=int(os.getenv("KNOWLEDGE_UPLOAD_MAX_BYTES", str(1 * 1024 * 1024))),
        langsmith_tracing=os.getenv("LANGCHAIN_TRACING_V2", "false").lower() in ("1", "true", "yes"),
        langsmith_api_key=os.getenv("LANGCHAIN_API_KEY", "").strip(),
        langsmith_project=os.getenv("LANGCHAIN_PROJECT", "opsagent-ai").strip(),
        langsmith_endpoint=os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com").strip(),
        oidc_redirect_base_url=os.getenv("OIDC_REDIRECT_BASE_URL", "http://localhost:5173").rstrip("/"),
        oidc_microsoft_client_id=os.getenv("OIDC_MICROSOFT_CLIENT_ID", "").strip(),
        oidc_microsoft_client_secret=os.getenv("OIDC_MICROSOFT_CLIENT_SECRET", "").strip(),
        oidc_microsoft_tenant_id=os.getenv("OIDC_MICROSOFT_TENANT_ID", "common").strip(),
        oidc_google_client_id=os.getenv("OIDC_GOOGLE_CLIENT_ID", "").strip(),
        oidc_google_client_secret=os.getenv("OIDC_GOOGLE_CLIENT_SECRET", "").strip(),
        oidc_group_role_map=os.getenv("OIDC_GROUP_ROLE_MAP", "{}").strip(),
        saml_idp_metadata_url=os.getenv("SAML_IDP_METADATA_URL", "").strip(),
        saml_sp_entity_id=os.getenv("SAML_SP_ENTITY_ID", "").strip(),
        saml_sp_acs_url=os.getenv("SAML_SP_ACS_URL", "").strip(),
        saml_idp_cert=os.getenv("SAML_IDP_CERT", "").strip(),
        saml_group_attribute=os.getenv("SAML_GROUP_ATTRIBUTE", "groups").strip(),
        saml_group_role_map=os.getenv("SAML_GROUP_ROLE_MAP", "{}").strip(),
        gdpr_enabled=os.getenv("GDPR_ENABLED", "true").lower() in ("1", "true", "yes"),
        encryption_at_rest_key=os.getenv("ENCRYPTION_AT_REST_KEY", "").strip(),
        data_residency_region=os.getenv("DATA_RESIDENCY_REGION", "").strip().lower(),
        retention_gdpr_days=int(os.getenv("RETENTION_GDPR_DAYS", "30")),
    )
    _warn_placeholder_config(settings)
    return settings


_MIN_JWT_SECRET_LEN = 32  # HS256 needs at minimum 256 bits of key material


def _warn_placeholder_config(settings: Settings) -> None:
    is_prod = os.getenv("APP_ENV", "dev").lower() in ("prod", "production")
    _validate_jwt_secret(settings.jwt_secret, is_prod)
    _validate_llm_key(settings.llm_provider, settings.llm_api_key)


def _validate_jwt_secret(secret: str, is_prod: bool) -> None:
    """Enforce JWT_SECRET strength — two checks, no string matching."""

    if not secret:
        msg = (
            "JWT_SECRET is not set. "
            "Generate one with: python -c \"import secrets; print(secrets.token_urlsafe(64))\""
        )
        if is_prod:
            raise RuntimeError(msg)
        logger.warning("%s  Auth is disabled until a secret is configured.", msg)
        return

    if len(secret) < _MIN_JWT_SECRET_LEN:
        msg = (
            f"JWT_SECRET is only {len(secret)} characters — minimum is {_MIN_JWT_SECRET_LEN}. "
            f"A short secret is brute-forceable regardless of its value. "
            f"Generate a strong one with: python -c \"import secrets; print(secrets.token_urlsafe(64))\""
        )
        raise RuntimeError(msg)


def _validate_llm_key(provider: str, key: str) -> None:
    if provider != "disabled" and not key:
        logger.warning(
            "LLM_PROVIDER=%s but LLM_API_KEY is not set. "
            "LLM calls will fail. Set a real key or use LLM_PROVIDER=disabled.",
            provider,
        )
