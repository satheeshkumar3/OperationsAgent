from __future__ import annotations


class ToolSelector:
    """Selects which registered tool to run for a message in the 'tool' route.

    Priority order (most specific first):
      1. get_transactions  — transaction / payment / history keywords
      2. get_accounts      — account / balance keywords
      3. get_customers     — customer / user / client keywords
      4. search_knowledge  — explicit knowledge search via tool route
    """

    def select(self, message: str) -> str | None:
        normalized = message.strip().lower()

        if any(kw in normalized for kw in (
            "transaction", "transactions",
            "payment", "payments",
            "transfer", "transfers",
            "debit", "credit",
            "history",
        )):
            return "get_transactions"

        if any(kw in normalized for kw in (
            "account", "accounts",
            "balance", "balances",
        )):
            return "get_accounts"

        # Search by name/email is more specific than generic customer lookup
        if any(kw in normalized for kw in (
            "search for", "find customer", "look up customer",
            "lookup customer", "search customer",
        )):
            return "search_customers"

        if any(kw in normalized for kw in (
            "customer", "customers",
            "user", "users",
            "client", "clients",
        )):
            return "get_customers"

        if any(kw in normalized for kw in (
            "search knowledge", "find in knowledge",
            "search document", "look up policy",
            "knowledge base",
        )):
            return "search_knowledge"

        return None
