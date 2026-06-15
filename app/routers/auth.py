from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm

from app.models import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserPublic,
    UserRecord,
)
from app.security.dependencies import get_current_user
from app.services.auth_service import (
    AuthenticationError,
    AuthService,
    RegistrationError,
)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


def _auth_service(request: Request) -> AuthService:
    return request.app.state.auth_service


@router.post("/register", response_model=UserPublic, status_code=status.HTTP_201_CREATED)
async def register(
    request: RegisterRequest,
    auth: AuthService = Depends(_auth_service),
) -> UserPublic:
    try:
        return await auth.register(request)
    except RegistrationError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/login", response_model=TokenResponse)
async def login_json(
    request: LoginRequest,
    auth: AuthService = Depends(_auth_service),
) -> TokenResponse:
    try:
        return await auth.login(request.username, request.password, tenant_slug=request.tenant)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)
        ) from exc


@router.post("/token", response_model=TokenResponse)
async def login_form(
    form: OAuth2PasswordRequestForm = Depends(),
    auth: AuthService = Depends(_auth_service),
) -> TokenResponse:
    """OAuth2 password-flow endpoint, kept separate so OpenAPI's
    `tokenUrl` points at a strictly form-encoded route. Swagger's Authorize
    dialog uses this.
    """
    try:
        return await auth.login(form.username, form.password)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)
        ) from exc


@router.get("/me", response_model=UserPublic)
async def me(user: UserRecord = Depends(get_current_user)) -> UserPublic:
    return UserPublic(username=user.username, scopes=user.scopes, is_active=user.is_active)
