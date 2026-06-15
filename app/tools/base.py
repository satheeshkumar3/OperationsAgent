from __future__ import annotations

from abc import ABC, abstractmethod


class AgentTool(ABC):
    name: str
    description: str
    required_scopes: list[str] = []

    @abstractmethod
    async def run(self, message: str) -> str:
        pass


class ActionTool(AgentTool):
    """Base class for side-effecting tools that require human approval.

    Subclasses must implement:
      - extract_params(message)  -- pull structured params from free text
      - execute(params)          -- perform the actual action (called only
                                    after the approval is granted)

    run() is intentionally blocked -- callers must go through the approval
    service rather than running the tool directly.
    """

    action_name: str
    action_description: str

    async def run(self, message: str) -> str:
        return (
            f"Action '{self.action_name}' requires approval before it can execute. "
            "An approval request has been submitted."
        )

    @abstractmethod
    def extract_params(self, message: str) -> dict[str, str]:
        """Extract structured parameters from a free-text user message.

        Returns a dict of string key-value pairs suitable for storing in the
        approval record (e.g. {"account_id": "42"}).
        """

    @abstractmethod
    async def execute(self, params: dict[str, str]) -> str:
        """Perform the side-effecting operation.

        Called only after the approval has been granted by an authorized user.
        Should return a short human-readable result string.
        """
