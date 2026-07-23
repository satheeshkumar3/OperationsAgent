from __future__ import annotations

import asyncio
import logging
import time

import httpx

from app.exceptions import BackendServiceError
from app.models import CustomerSummary

logger = logging.getLogger(__name__)

# ── Retry config ─────────────────────────────────────────────────────────────
_RETRY_ATTEMPTS = 3
_RETRY_BACKOFF  = 0.5   # doubles each attempt: 0.5s → 1.0s → 2.0s

# ── Circuit breaker config ────────────────────────────────────────────────────
_CB_FAILURE_THRESHOLD = 5    # consecutive failures before opening
_CB_RECOVERY_TIMEOUT  = 30.0 # seconds in OPEN before trying HALF_OPEN


class _CircuitBreaker:
    """Three-state circuit breaker: CLOSED → OPEN → HALF_OPEN → CLOSED.

    CLOSED    : Normal operation. Failures accumulate toward threshold.
    OPEN      : All calls fail fast (BackendServiceError) without hitting backend.
    HALF_OPEN : One test request allowed. Success → CLOSED. Failure → OPEN.
    """

    _CLOSED    = "closed"
    _OPEN      = "open"
    _HALF_OPEN = "half_open"

    def __init__(
        self,
        failure_threshold: int   = _CB_FAILURE_THRESHOLD,
        recovery_timeout:  float = _CB_RECOVERY_TIMEOUT,
    ) -> None:
        self._state          = self._CLOSED
        self._failure_count  = 0
        self._last_fail_time: float | None = None
        self._threshold      = failure_threshold
        self._recovery       = recovery_timeout

    def _transition(self, new_state: str) -> None:
        if self._state != new_state:
            logger.warning("BackendClient circuit breaker: %s → %s", self._state, new_state)
            self._state = new_state
            # Publish metric when breaker opens (imported lazily to avoid circular dep)
            if new_state == self._OPEN:
                try:
                    from app.observability.metrics import AgentMetrics  # noqa: F401
                    # Metric recorded by the caller via backend_client.circuit_state check
                except Exception:
                    pass

    def allow_request(self) -> bool:
        if self._state == self._CLOSED:
            return True
        if self._state == self._OPEN:
            if self._last_fail_time and time.monotonic() - self._last_fail_time > self._recovery:
                self._transition(self._HALF_OPEN)
                return True   # let one test request through
            return False
        # HALF_OPEN — already letting one through
        return True

    def record_success(self) -> None:
        self._failure_count = 0
        self._transition(self._CLOSED)

    def record_failure(self) -> None:
        self._failure_count += 1
        self._last_fail_time = time.monotonic()
        if self._state == self._HALF_OPEN or self._failure_count >= self._threshold:
            self._transition(self._OPEN)


async def _with_retry(fn, description: str, cb: _CircuitBreaker):
    """Retry with exponential backoff, gated by circuit breaker."""
    if not cb.allow_request():
        raise BackendServiceError(
            f"Java backend circuit breaker OPEN — {description} skipped. "
            "Backend appears to be down. Try again shortly."
        )

    last_exc: Exception | None = None
    for attempt in range(1, _RETRY_ATTEMPTS + 1):
        try:
            result = await fn()
            cb.record_success()
            return result
        except httpx.TimeoutException as exc:
            last_exc = exc
            cb.record_failure()
            if attempt < _RETRY_ATTEMPTS:
                wait = _RETRY_BACKOFF * (2 ** (attempt - 1))
                logger.warning(
                    "Backend timeout on %s (attempt %d/%d) — retrying in %.1fs",
                    description, attempt, _RETRY_ATTEMPTS, wait,
                )
                await asyncio.sleep(wait)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code >= 500 and attempt < _RETRY_ATTEMPTS:
                last_exc = exc
                cb.record_failure()
                wait = _RETRY_BACKOFF * (2 ** (attempt - 1))
                logger.warning(
                    "Backend %d on %s (attempt %d/%d) — retrying in %.1fs",
                    exc.response.status_code, description, attempt, _RETRY_ATTEMPTS, wait,
                )
                await asyncio.sleep(wait)
            else:
                cb.record_failure()
                raise BackendServiceError(
                    f"Java backend returned {exc.response.status_code} for {description}."
                ) from exc
        except httpx.HTTPError as exc:
            cb.record_failure()
            raise BackendServiceError(
                f"Java backend call failed for {description}: {exc}"
            ) from exc

    raise BackendServiceError(
        f"Java backend unreachable for {description} after {_RETRY_ATTEMPTS} attempts."
    ) from last_exc


class BackendClient:
    def __init__(self, base_url: str, timeout_seconds: float, api_key: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        headers = {"X-Api-Key": api_key} if api_key else {}
        self._client = httpx.AsyncClient(timeout=timeout_seconds, headers=headers)
        self._cb     = _CircuitBreaker()

    async def aclose(self) -> None:
        await self._client.aclose()

    @property
    def circuit_state(self) -> str:
        return self._cb._state

    async def fetch_customers(self) -> list[CustomerSummary]:
        url = f"{self.base_url}/api/v1/banking/customers"

        async def _call():
            r = await self._client.get(url)
            r.raise_for_status()
            return [CustomerSummary.model_validate(item) for item in r.json()]

        return await _with_retry(_call, "fetch_customers", self._cb)

    async def search_customers(self, query: str) -> list[CustomerSummary]:
        url = f"{self.base_url}/api/v1/banking/customers"

        async def _call():
            r = await self._client.get(url, params={"q": query})
            r.raise_for_status()
            return [CustomerSummary.model_validate(item) for item in r.json()]

        return await _with_retry(_call, f"search_customers({query!r})", self._cb)

    async def update_kyc_status(self, customer_id: str, kyc_status: str) -> dict:
        url = f"{self.base_url}/api/v1/banking/customers/{customer_id}/kyc-status"

        async def _call():
            r = await self._client.patch(
                url,
                json={"kycStatus": kyc_status},
                headers={"Content-Type": "application/json"},
            )
            r.raise_for_status()
            return r.json()

        return await _with_retry(_call, f"update_kyc_status({customer_id}→{kyc_status})", self._cb)

    async def create_dispute(self, customer_id: str, account_id: str | None,
                             amount: str, description: str) -> dict:
        url = f"{self.base_url}/api/v1/banking/disputes"
        body: dict = {
            "customerId": int(customer_id),
            "amount": float(amount),
            "description": description,
        }
        if account_id:
            body["accountId"] = int(account_id)

        async def _call():
            r = await self._client.post(
                url,
                json=body,
                headers={"Content-Type": "application/json"},
            )
            r.raise_for_status()
            return r.json()

        return await _with_retry(_call, f"create_dispute(customer={customer_id})", self._cb)

    async def get_dispute(self, dispute_id: str) -> dict:
        url = f"{self.base_url}/api/v1/banking/disputes/{dispute_id}"

        async def _call():
            r = await self._client.get(url)
            r.raise_for_status()
            return r.json()

        return await _with_retry(_call, f"get_dispute({dispute_id})", self._cb)

    async def fetch_accounts(self, customer_id: str | None = None) -> list[dict]:
        """GET /api/v1/banking/accounts  or  /customers/{id}/accounts."""
        if customer_id:
            url = f"{self.base_url}/api/v1/banking/customers/{customer_id}/accounts"
        else:
            url = f"{self.base_url}/api/v1/banking/accounts"

        async def _call():
            r = await self._client.get(url)
            r.raise_for_status()
            return r.json()

        return await _with_retry(_call, "fetch_accounts", self._cb)

    async def fetch_transactions(self, account_id: str | None = None) -> list[dict]:
        """GET /api/v1/banking/transactions  or  /accounts/{id}/transactions."""
        if account_id:
            url = f"{self.base_url}/api/v1/banking/accounts/{account_id}/transactions"
        else:
            url = f"{self.base_url}/api/v1/banking/transactions"

        async def _call():
            r = await self._client.get(url)
            r.raise_for_status()
            return r.json()

        return await _with_retry(_call, "fetch_transactions", self._cb)

    async def update_account_status(self, account_id: str, new_status: str) -> dict:
        """PATCH /api/v1/banking/accounts/{id}/status → FROZEN | ACTIVE | REVIEW."""
        url = f"{self.base_url}/api/v1/banking/accounts/{account_id}/status"

        async def _call():
            r = await self._client.patch(
                url,
                json={"status": new_status},
                headers={"Content-Type": "application/json"},
            )
            r.raise_for_status()
            return r.json()

        return await _with_retry(_call, f"update_account_status({account_id}→{new_status})", self._cb)
