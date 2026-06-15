from __future__ import annotations

from app.approval.postgres_store import PostgresApprovalStore
from app.persistence.bundle import PersistenceBundle


def build_approval_store(bundle: PersistenceBundle) -> PostgresApprovalStore:
    return PostgresApprovalStore(engine=bundle.engine)
