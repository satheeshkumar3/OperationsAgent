"""SSO router — OIDC (Microsoft Entra, Google) and SAML (Okta, Azure AD).

OIDC flow
---------
1. GET  /api/v1/auth/oidc/{provider}/login
   → generates PKCE, stores state+verifier in a signed httponly cookie, redirects to IdP.

2. GET  /api/v1/auth/oidc/{provider}/callback?code=...&state=...
   → validates state cookie, exchanges code for tokens, validates ID token via JWKS,
     maps IdP groups → scopes, upserts user, issues OpsAgent JWT.
   → redirects browser to /auth/callback?token=<jwt>

SAML flow
---------
1. GET  /api/v1/auth/saml/login        → builds SAML AuthnRequest, redirects to IdP SSO URL.
2. POST /api/v1/auth/saml/callback     → validates assertion, upserts user, issues JWT.
   → returns HTML with JS redirect to /auth/callback?token=<jwt>
3. GET  /api/v1/auth/saml/metadata     → SP metadata XML for IdP registration.

Config endpoint
---------------
GET /api/v1/auth/sso/providers  → JSON list of enabled providers (used by the frontend
                                   to show/hide SSO buttons without hard-coding env vars).
"""
from __future__ import annotations

import logging
import secrets
from typing import Any
from urllib.parse import urlencode

import jwt as pyjwt
from fastapi import APIRouter, Form, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response as FastAPIResponse

from app.services.sso.oidc_service import OidcUserInfo, generate_pkce
from app.services.sso.role_mapper import map_groups_to_scopes

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/auth", tags=["sso"])

_PKCE_COOKIE = "opsagent_pkce"
_COOKIE_MAX_AGE = 600  # 10 minutes — plenty of time to complete the IdP login


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _settings(request: Request):
    return request.app.state.settings


def _auth_service(request: Request):
    return request.app.state.auth_service


def _oidc_providers(request: Request) -> dict:
    return request.app.state.oidc_providers


def _saml_service(request: Request):
    return request.app.state.saml_service


def _sign_pkce_cookie(state: str, code_verifier: str, provider: str, jwt_secret: str) -> str:
    """Encode PKCE state in a short-lived signed JWT so no server-side session is needed."""
    return pyjwt.encode(
        {"state": state, "code_verifier": code_verifier, "provider": provider},
        jwt_secret,
        algorithm="HS256",
    )


def _verify_pkce_cookie(cookie_value: str, jwt_secret: str) -> dict[str, str]:
    try:
        return pyjwt.decode(cookie_value, jwt_secret, algorithms=["HS256"])
    except pyjwt.PyJWTError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or expired SSO state") from exc


def _frontend_callback_redirect(token: str, redirect_base: str) -> RedirectResponse:
    url = f"{redirect_base}/auth/callback?{urlencode({'token': token})}"
    response = RedirectResponse(url=url, status_code=status.HTTP_302_FOUND)
    # Clear the PKCE cookie on successful completion
    response.delete_cookie(_PKCE_COOKIE)
    return response


def _frontend_callback_html(token: str, redirect_base: str) -> HTMLResponse:
    """Used for SAML callback (POST) — JS redirect since HTTP redirect on POST body is lost."""
    url = f"{redirect_base}/auth/callback?{urlencode({'token': token})}"
    html = f"""<!doctype html>
<html><head><meta charset="utf-8">
<script>window.location.replace({url!r});</script>
</head><body>Signing you in…</body></html>"""
    return HTMLResponse(content=html)


# ---------------------------------------------------------------------------
# Config discovery
# ---------------------------------------------------------------------------

@router.get("/sso/providers")
async def list_sso_providers(request: Request) -> JSONResponse:
    """Return which SSO providers are currently configured.

    The frontend calls this on load to decide which SSO buttons to render.
    """
    providers = _oidc_providers(request)
    saml = _saml_service(request)
    return JSONResponse({
        "oidc": list(providers.keys()),
        "saml": saml.enabled if saml else False,
    })


# ---------------------------------------------------------------------------
# OIDC routes
# ---------------------------------------------------------------------------

@router.get("/oidc/{provider}/login")
async def oidc_login(provider: str, request: Request) -> RedirectResponse:
    providers = _oidc_providers(request)
    if provider not in providers:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"OIDC provider '{provider}' is not configured")

    settings = _settings(request)
    code_verifier, code_challenge = generate_pkce()
    state = secrets.token_urlsafe(32)

    auth_url = providers[provider].authorization_url(state, code_challenge)

    response = RedirectResponse(url=auth_url, status_code=status.HTTP_302_FOUND)
    response.set_cookie(
        key=_PKCE_COOKIE,
        value=_sign_pkce_cookie(state, code_verifier, provider, settings.jwt_secret),
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
        max_age=_COOKIE_MAX_AGE,
        path="/api/v1/auth",
    )
    return response


@router.get("/oidc/{provider}/callback")
async def oidc_callback(
    provider: str,
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> RedirectResponse:
    settings = _settings(request)

    if error:
        logger.warning("OIDC provider '%s' returned error: %s", provider, error)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=f"IdP returned error: {error}")

    if not code or not state:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Missing code or state parameter")

    # Validate PKCE cookie
    cookie_value = request.cookies.get(_PKCE_COOKIE)
    if not cookie_value:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="SSO state cookie missing — please try signing in again")

    claims = _verify_pkce_cookie(cookie_value, settings.jwt_secret)
    if claims.get("state") != state or claims.get("provider") != provider:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="SSO state mismatch")

    providers = _oidc_providers(request)
    if provider not in providers:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"OIDC provider '{provider}' is not configured")

    oidc = providers[provider]

    # Exchange authorization code for tokens
    try:
        token_response = await oidc.exchange_code(code, claims["code_verifier"])
    except Exception as exc:
        logger.error("OIDC token exchange failed for provider '%s': %s", provider, exc)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Token exchange with IdP failed") from exc

    id_token = token_response.get("id_token")
    if not id_token:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="IdP did not return an id_token")

    # Validate ID token signature and claims via JWKS
    try:
        id_claims = oidc.validate_id_token(id_token)
    except Exception as exc:
        logger.error("OIDC ID token validation failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="ID token validation failed") from exc

    user_info: OidcUserInfo = oidc.extract_user_info(id_claims)
    if not user_info.email:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="IdP did not provide an email address")

    scopes = map_groups_to_scopes(user_info.groups, settings.oidc_group_role_map)
    token_data = await _auth_service(request).login_or_register_sso(user_info.email, scopes)

    logger.info("SSO login via %s: user=%s scopes=%s", provider, user_info.email, scopes)
    return _frontend_callback_redirect(token_data.access_token, settings.oidc_redirect_base_url)


# ---------------------------------------------------------------------------
# SAML routes
# ---------------------------------------------------------------------------

@router.get("/saml/login")
async def saml_login(request: Request) -> RedirectResponse:
    saml = _saml_service(request)
    if not saml or not saml.enabled:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="SAML SSO is not configured")

    https = request.url.scheme == "https"
    http_host = request.headers.get("host", request.url.netloc)
    try:
        sso_url = saml.login_url(http_host=http_host, https=https)
    except Exception as exc:
        logger.error("Failed to build SAML login URL: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="SAML configuration error") from exc

    return RedirectResponse(url=sso_url, status_code=status.HTTP_302_FOUND)


@router.post("/saml/callback")
async def saml_callback(
    request: Request,
    SAMLResponse: str = Form(...),
    RelayState: str = Form(default=""),
) -> HTMLResponse:
    saml = _saml_service(request)
    if not saml or not saml.enabled:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="SAML SSO is not configured")

    settings = _settings(request)
    https = request.url.scheme == "https"
    http_host = request.headers.get("host", request.url.netloc)
    path = request.url.path
    query = request.url.query

    try:
        user_info = saml.process_response(
            http_host=http_host,
            path=path,
            query=query,
            post_data={"SAMLResponse": SAMLResponse, "RelayState": RelayState},
            https=https,
        )
    except ValueError as exc:
        logger.warning("SAML response validation failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("SAML processing error: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="SAML processing failed") from exc

    scopes = map_groups_to_scopes(user_info.groups, settings.saml_group_role_map)
    username = user_info.email or user_info.name_id
    token_data = await _auth_service(request).login_or_register_sso(username, scopes)

    logger.info("SAML login: user=%s scopes=%s", username, scopes)
    return _frontend_callback_html(token_data.access_token, settings.oidc_redirect_base_url)


@router.get("/saml/metadata", response_class=FastAPIResponse)
async def saml_metadata(request: Request) -> FastAPIResponse:
    saml = _saml_service(request)
    if not saml or not saml.enabled:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="SAML SSO is not configured")
    try:
        xml = saml.sp_metadata()
    except Exception as exc:
        logger.error("Failed to generate SAML SP metadata: %s", exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Could not generate SP metadata") from exc
    return FastAPIResponse(content=xml, media_type="application/xml")
