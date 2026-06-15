from __future__ import annotations

from app.persistence.bundle import PersistenceBundle
from app.services.memory.postgres import PostgresMemoryService


def build_memory_service(bundle: PersistenceBundle) -> PostgresMemoryService:
    return PostgresMemoryService(bundle.session_factory)
