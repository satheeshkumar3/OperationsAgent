from __future__ import annotations

from app.persistence.bundle import PersistenceBundle
from app.services.users.postgres import PostgresUserStore


def build_user_store(bundle: PersistenceBundle) -> PostgresUserStore:
    return PostgresUserStore(bundle.session_factory)
