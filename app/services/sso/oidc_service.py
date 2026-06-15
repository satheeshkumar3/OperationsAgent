from __future__ import annotations

import base64
import hashlib
import logging
import secrets
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode

import httpx
import jwt
from jwt import PyJWKClient

logger = logging.getLogger(__name__)


@dataclass
class OidcUserInfo:
    subject: str       # IdP-unique user identifier
    email: str
    name: str
    groups: list[str] = field(default_factory=list)


def generate_pkce() -> tuple[str, str]:
    """Return (code_verifier, code_challenge) for PKCE S256."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode()).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return verifier, challenge


class _OidcProvider:
    """Base OIDC authorization-code + PKCE provider."""

    name: str
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str
    issuer: str
    extra_scopes: list[str] = []

    def __init__(self, client_id: str, client_secret: str, redirect_uri: str) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        self._jwks_client = PyJWKClient(self.jwks_uri, cache_keys=True)

    @property
    def enabled(self) -> bool:
        return bool(self.client_id and self.client_secret)

    def authorization_url(self, state: str, code_challenge: str) -> str:
        scopes = ["openid", "email", "profile"] + self.extra_scopes
        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "redirect_uri": self.redirect_uri,
            "scope": " ".join(scopes),
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        return f"{self.authorization_endpoint}?{urlencode(params)}"

    async def exchange_code(self, code: str, code_verifier: str) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                self.token_endpoint,
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": self.redirect_uri,
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "code_verifier": code_verifier,
                },
                headers={"Accept": "application/json"},
            )
            resp.raise_for_status()
            return resp.json()

    def validate_id_token(self, id_token: str) -> dict[str, Any]:
        signing_key = self._jwks_client.get_signing_key_from_jwt(id_token)
        return jwt.decode(
            id_token,
            signing_key.key,
            algorithms=["RS256"],
            audience=self.client_id,
            issuer=self.issuer,
        )

    def extract_user_info(self, claims: dict[str, Any]) -> OidcUserInfo:  # pragma: no cover
        raise NotImplementedError


class MicrosoftOidcProvider(_OidcProvider):
    name = "microsoft"
    extra_scopes = ["offline_access"]

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        tenant_id: str,
        redirect_uri: str,
    ) -> None:
        base = f"https://login.microsoftonline.com/{tenant_id}/v2.0"
        self.authorization_endpoint = f"{base}/authorize"
        self.token_endpoint = f"{base}/token"
        self.jwks_uri = f"https://login.microsoftonline.com/{tenant_id}/discovery/v2.0/keys"
        self.issuer = f"https://login.microsoftonline.com/{tenant_id}/v2.0"
        super().__init__(client_id, client_secret, redirect_uri)

    def extract_user_info(self, claims: dict[str, Any]) -> OidcUserInfo:
        email = claims.get("email") or claims.get("preferred_username", "")
        # Microsoft puts group object IDs in the "groups" claim when the app
        # manifest has "groupMembershipClaims": "SecurityGroup".
        groups: list[str] = claims.get("groups", [])
        # Also check the roles claim (app roles assigned in Entra).
        roles: list[str] = claims.get("roles", [])
        return OidcUserInfo(
            subject=claims["sub"],
            email=email,
            name=claims.get("name", email),
            groups=groups + roles,
        )


class GoogleOidcProvider(_OidcProvider):
    name = "google"
    authorization_endpoint = "https://accounts.google.com/o/oauth2/v2/auth"
    token_endpoint = "https://oauth2.googleapis.com/token"
    jwks_uri = "https://www.googleapis.com/oauth2/v3/certs"
    issuer = "https://accounts.google.com"

    def extract_user_info(self, claims: dict[str, Any]) -> OidcUserInfo:
        email = claims.get("email", "")
        return OidcUserInfo(
            subject=claims["sub"],
            email=email,
            name=claims.get("name", email),
            groups=[],  # Google ID tokens don't carry group membership
        )


def build_oidc_providers(
    *,
    redirect_base_url: str,
    microsoft_client_id: str,
    microsoft_client_secret: str,
    microsoft_tenant_id: str,
    google_client_id: str,
    google_client_secret: str,
) -> dict[str, _OidcProvider]:
    providers: dict[str, _OidcProvider] = {}

    ms = MicrosoftOidcProvider(
        client_id=microsoft_client_id,
        client_secret=microsoft_client_secret,
        tenant_id=microsoft_tenant_id,
        redirect_uri=f"{redirect_base_url}/api/v1/auth/oidc/microsoft/callback",
    )
    if ms.enabled:
        providers["microsoft"] = ms

    google = GoogleOidcProvider(
        client_id=google_client_id,
        client_secret=google_client_secret,
        redirect_uri=f"{redirect_base_url}/api/v1/auth/oidc/google/callback",
    )
    if google.enabled:
        providers["google"] = google

    return providers
