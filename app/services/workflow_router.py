class Route:
    ACTION    = "action"
    TOOL      = "tool"
    RETRIEVAL = "retrieval"
    BASIC     = "basic"


_ACTION_KEYWORDS = (
    "freeze account",
    "unfreeze account",
    "freeze customer",
    "unfreeze customer",
    "flag for review",
    "flag account",
    "flag customer",
    "lock account",
    "unlock account",
)

_TOOL_KEYWORDS = (
    "customer",
    "customers",
    "account",
    "accounts",
    "balance",
    "transaction",
    "transactions",
    "list all",
    "show all",
    "get all",
)

_RETRIEVAL_KEYWORDS = (
    "kyc", "aml", "compliance", "regulation", "regulatory",
    "policy", "policies",
    "loan", "loans", "mortgage", "overdraft", "credit card",
    "savings", "interest rate", "fee", "fees", "charge",
    "dispute", "chargeback", "fraud", "suspicious",
    "complaint", "complaints",
    "procedure", "process", "guideline", "guidelines",
    "rule", "rules", "requirement", "requirements",
    "how to", "how do",
    "knowledge", "document", "documents", "sop",
    "what is", "explain", "define",
)


class WorkflowRouter:
    def route(self, message: str) -> str:
        normalized = message.strip().lower()

        has_action    = any(kw in normalized for kw in _ACTION_KEYWORDS)
        has_tool      = any(kw in normalized for kw in _TOOL_KEYWORDS)
        has_retrieval = any(kw in normalized for kw in _RETRIEVAL_KEYWORDS)

        # ACTION always wins — side-effecting operations are unambiguous
        if has_action:
            return Route.ACTION

        # When BOTH tool and retrieval keywords present (e.g. "accounts policy"),
        # prefer RETRIEVAL — knowledge intent is more specific than data lookup
        if has_tool and has_retrieval:
            return Route.RETRIEVAL

        if has_tool:
            return Route.TOOL

        if has_retrieval:
            return Route.RETRIEVAL

        return Route.BASIC
