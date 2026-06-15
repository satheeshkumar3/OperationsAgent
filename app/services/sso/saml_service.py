from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


@dataclass
class SamlUserInfo:
    name_id: str       # SAML NameID — used as username
    email: str
    name: str
    groups: list[str] = field(default_factory=list)


class SamlService:
    """Thin wrapper around python3-saml for SP-initiated SSO.

    python3-saml requires libxmlsec1 at runtime.
    Docker: apt-get install -y libxmlsec1-dev libxml2-dev pkg-config
    """

    def __init__(
        self,
        sp_entity_id: str,
        sp_acs_url: str,
        idp_metadata_url: str,
        idp_cert: str,
        group_attribute: str = "groups",
    ) -> None:
        self._sp_entity_id = sp_entity_id
        self._sp_acs_url = sp_acs_url
        self._idp_metadata_url = idp_metadata_url
        self._idp_cert = idp_cert
        self._group_attribute = group_attribute
        self._idp_sso_url: str = ""
        self._idp_entity_id: str = ""

    @property
    def enabled(self) -> bool:
        return bool(self._sp_entity_id and self._sp_acs_url and self._idp_cert)

    async def initialize(self) -> None:
        """Fetch IdP metadata at startup to extract SSO URL and entity ID."""
        if not self._idp_metadata_url:
            return
        try:
            import httpx
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(self._idp_metadata_url)
                resp.raise_for_status()
                self._parse_metadata(resp.text)
        except Exception as exc:
            logger.warning("Failed to fetch SAML IdP metadata from %s: %s", self._idp_metadata_url, exc)

    def _parse_metadata(self, xml: str) -> None:
        try:
            from onelogin.saml2.idp_metadata_parser import OneLogin_Saml2_IdPMetadataParser
            parsed = OneLogin_Saml2_IdPMetadataParser.parse(xml)
            idp = parsed.get("idp", {})
            self._idp_entity_id = idp.get("entityId", "")
            self._idp_sso_url = (
                idp.get("singleSignOnService", {}).get("url", "")
            )
            logger.info("SAML IdP metadata loaded: entityId=%s ssoUrl=%s", self._idp_entity_id, self._idp_sso_url)
        except Exception as exc:
            logger.warning("Failed to parse SAML IdP metadata: %s", exc)

    def _settings(self) -> dict[str, Any]:
        parsed = urlparse(self._sp_acs_url)
        base_url = f"{parsed.scheme}://{parsed.netloc}"
        return {
            "strict": True,
            "debug": False,
            "sp": {
                "entityId": self._sp_entity_id,
                "assertionConsumerService": {
                    "url": self._sp_acs_url,
                    "binding": "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST",
                },
                "NameIDFormat": "urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress",
                "x509cert": "",
                "privateKey": "",
            },
            "idp": {
                "entityId": self._idp_entity_id or self._sp_entity_id,
                "singleSignOnService": {
                    "url": self._idp_sso_url,
                    "binding": "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect",
                },
                "x509cert": self._idp_cert,
            },
        }

    def _build_request(self, http_host: str, path: str, query: str, post: dict, https: bool) -> dict:
        return {
            "https": "on" if https else "off",
            "http_host": http_host,
            "script_name": path,
            "get_data": dict(item.split("=", 1) for item in query.split("&") if "=" in item) if query else {},
            "post_data": post,
        }

    def login_url(self, http_host: str, https: bool = True) -> str:
        from onelogin.saml2.auth import OneLogin_Saml2_Auth
        req = self._build_request(http_host, "/api/v1/auth/saml/login", "", {}, https)
        auth = OneLogin_Saml2_Auth(req, self._settings())
        return auth.login()

    def process_response(
        self,
        http_host: str,
        path: str,
        query: str,
        post_data: dict,
        https: bool = True,
    ) -> SamlUserInfo:
        from onelogin.saml2.auth import OneLogin_Saml2_Auth

        req = self._build_request(http_host, path, query, post_data, https)
        auth = OneLogin_Saml2_Auth(req, self._settings())
        auth.process_response()

        errors = auth.get_errors()
        if errors:
            raise ValueError(f"SAML response validation failed: {errors}")
        if not auth.is_authenticated():
            raise ValueError("SAML authentication unsuccessful")

        attrs = auth.get_attributes()
        name_id = auth.get_nameid()
        email = self._first_attr(attrs, ["email", "mail", "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress"]) or name_id
        name = self._first_attr(attrs, ["displayName", "cn", "http://schemas.microsoft.com/identity/claims/displayname"]) or email
        groups = attrs.get(self._group_attribute, [])

        return SamlUserInfo(
            name_id=name_id,
            email=email,
            name=name,
            groups=groups,
        )

    def sp_metadata(self) -> str:
        from onelogin.saml2.settings import OneLogin_Saml2_Settings
        settings = OneLogin_Saml2_Settings(self._settings(), sp_validation_only=True)
        metadata = settings.get_sp_metadata()
        errors = settings.validate_metadata(metadata)
        if errors:
            logger.warning("SP metadata validation warnings: %s", errors)
        return metadata.decode() if isinstance(metadata, bytes) else metadata

    @staticmethod
    def _first_attr(attrs: dict, keys: list[str]) -> str:
        for k in keys:
            val = attrs.get(k)
            if val:
                return val[0] if isinstance(val, list) else str(val)
        return ""
