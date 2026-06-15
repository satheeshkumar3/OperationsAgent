from __future__ import annotations

from abc import ABC, abstractmethod

from app.approval.models import ApprovalRecord, ApprovalStatus


class ApprovalStore(ABC):

    @abstractmethod
    async def save(self, record: ApprovalRecord) -> None:
        """Insert or update an approval record."""

    @abstractmethod
    async def get(self, approval_id: str) -> ApprovalRecord | None:
        """Return the record with *approval_id*, or None."""

    @abstractmethod
    async def list_by_status(self, status: ApprovalStatus) -> list[ApprovalRecord]:
        """Return all records with the given status, newest first."""

    @abstractmethod
    async def list_all(self, limit: int = 100) -> list[ApprovalRecord]:
        """Return the *limit* most recent records regardless of status."""
