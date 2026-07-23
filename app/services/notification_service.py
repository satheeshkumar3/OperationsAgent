from __future__ import annotations

import asyncio
import logging
import os

import httpx

logger = logging.getLogger(__name__)

_WEBHOOK_URL = os.getenv("APPROVAL_WEBHOOK_URL", "").strip()
_TIMEOUT     = 5.0  # seconds


class NotificationService:
    """Fire-and-forget notifications when approvals are created.

    Sends a POST to APPROVAL_WEBHOOK_URL if configured. Silently no-ops if
    the env var is not set. Compatible with Slack incoming webhooks,
    generic HTTP endpoints, and n8n/Make.
    """

    def __init__(self, webhook_url: str = "") -> None:
        self._url = (webhook_url or _WEBHOOK_URL).strip()

    def is_configured(self) -> bool:
        return bool(self._url)

    async def notify_approval_pending(
        self,
        approval_id: str,
        action: str,
        reason: str,
        requested_by: str,
    ) -> None:
        if not self._url:
            return
        payload = {
            "text": (
                f":bell: *Approval Required* — `{action}`\n"
                f">Requested by: *{requested_by}*\n"
                f">Reason: {reason[:200]}\n"
                f">Approval ID: `{approval_id}`\n"
                f">Approve: `POST /api/v1/approvals/{approval_id}/approve`"
            ),
            "approval_id": approval_id,
            "action": action,
            "requested_by": requested_by,
        }
        asyncio.ensure_future(self._send(payload))

    async def _send(self, payload: dict) -> None:
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
                r = await client.post(self._url, json=payload)
                if r.status_code >= 400:
                    logger.warning(
                        "Approval webhook returned %d: %s", r.status_code, r.text[:200]
                    )
        except Exception as exc:
            logger.warning("Approval webhook failed (silently ignored): %s", exc)
