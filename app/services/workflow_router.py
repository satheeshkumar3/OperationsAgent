class Route:
    ACTION    = "action"
    TOOL      = "tool"
    RETRIEVAL = "retrieval"
    BASIC     = "basic"


_ACTION_KEYWORDS = (
    # exact phrases first (most specific)
    "freeze account",
    "freeze customer",
    "freeze the account",
    "freeze his account",
    "freeze her account",
    "freeze this account",
    "unfreeze account",
    "unfreeze customer",
    "unfreeze the account",
    "reactivate frozen",
    "reactivate account",
    "flag for review",
    "flag account",
    "flag customer",
    "lock account",
    "unlock account",
    "block account",
    # dispute actions
    "create dispute",
    "open dispute",
    "raise dispute",
    "file dispute",
    "initiate dispute",
    "submit dispute",
    "log dispute",
    "dispute transaction",
    "chargeback",
    # kyc actions
    "update kyc",
    "mark kyc",
    "set kyc",
    "verify kyc",
    "kyc verified",
    "kyc status",
    "kyc approved",
    "kyc rejected",
    "kyc expired",
)

# Question prefixes that signal policy/retrieval intent (not action)
_QUESTION_PREFIXES = (
    "when should", "when can", "when do", "when is",
    "why was", "why is", "why would",
    "if i were", "if you were", "what would happen",
    "what does it mean", "what does freeze",
    "should i freeze", "how should", "how can",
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
    # freeze-related policy questions
    "frozen", "freeze policy", "freeze the account",
    "circumstances", "what happens", "what detail",
    "logged", "authorization", "reversal", "reversed",
)


class WorkflowRouter:
    def route(self, message: str) -> str:
        normalized = message.strip().lower()

        # Question prefixes override action routing — "When should I freeze?" is retrieval
        is_question = any(normalized.startswith(p) or normalized.startswith("when ") or
                         normalized.startswith("why ") or normalized.startswith("if i") or
                         normalized.startswith("if you")
                         for p in _QUESTION_PREFIXES)

        has_action    = any(kw in normalized for kw in _ACTION_KEYWORDS)
        has_tool      = any(kw in normalized for kw in _TOOL_KEYWORDS)
        has_retrieval = any(kw in normalized for kw in _RETRIEVAL_KEYWORDS)

        # Typo-tolerant freeze detection: "freez" catches "freez account 12345"
        has_freeze_intent = ("freez" in normalized or "freeze" in normalized or "unfreez" in normalized)

        # ACTION wins — unless the message is clearly a question about freezing
        if has_action and not is_question:
            return Route.ACTION

        # Bare "freeze" or "freez" (typo) without question context → action
        if has_freeze_intent and not is_question and not has_retrieval:
            return Route.ACTION

        # When BOTH tool and retrieval keywords present (e.g. "accounts policy"),
        # prefer RETRIEVAL — knowledge intent is more specific than data lookup
        if has_tool and has_retrieval:
            return Route.RETRIEVAL

        # Freeze + question → retrieval (policy question, not command)
        if has_freeze_intent and is_question:
            return Route.RETRIEVAL

        if has_tool:
            return Route.TOOL

        if has_retrieval:
            return Route.RETRIEVAL

        return Route.BASIC
