from __future__ import annotations

CHAT_BASIC = "chat:basic"

TOOL_CUSTOMER_LOOKUP = "tool:customer_lookup"
TOOL_KNOWLEDGE_SEARCH = "tool:knowledge_search"

TOOL_ACCOUNT_FREEZE   = "tool:account_freeze"
TOOL_ACCOUNT_UNFREEZE = "tool:account_unfreeze"
TOOL_FLAG_REVIEW      = "tool:flag_review"
TOOL_CUSTOMER_SEARCH  = "tool:customer_search"
TOOL_KYC_UPDATE       = "tool:kyc_update"
TOOL_DISPUTE_CREATE   = "tool:dispute_create"

APPROVAL_READ  = "approval:read"
APPROVAL_WRITE = "approval:write"

ADMIN = "admin"


def default_scopes_for_role(role: str) -> list[str]:
    role = role.lower().strip()
    if role == "admin":
        return [ADMIN]
    if role == "agent_user":
        return [
            CHAT_BASIC,
            TOOL_KNOWLEDGE_SEARCH,
            TOOL_CUSTOMER_LOOKUP,
            TOOL_CUSTOMER_SEARCH,
            TOOL_ACCOUNT_FREEZE,
            TOOL_ACCOUNT_UNFREEZE,
            TOOL_FLAG_REVIEW,
            TOOL_DISPUTE_CREATE,
            TOOL_KYC_UPDATE,
            APPROVAL_READ,
        ]
    if role == "read_only":
        return [CHAT_BASIC, TOOL_KNOWLEDGE_SEARCH]
    return [CHAT_BASIC]


def user_has_scope(user_scopes: list[str], required: str) -> bool:
    if ADMIN in user_scopes:
        return True
    return required in user_scopes


def user_has_all_scopes(user_scopes: list[str], required: list[str]) -> bool:
    return all(user_has_scope(user_scopes, scope) for scope in required)
