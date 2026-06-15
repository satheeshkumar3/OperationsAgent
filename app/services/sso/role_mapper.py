from __future__ import annotations

import json
import logging

from app.security.scopes import default_scopes_for_role

logger = logging.getLogger(__name__)


def map_groups_to_scopes(groups: list[str], group_role_map_json: str) -> list[str]:
    """Map IdP group names to OpsAgent scopes using a JSON config string.

    group_role_map_json example:
        '{"BankAdmins": "admin", "BankAgents": "agent_user", "ReadOnly": "read_only"}'

    The first matching group wins. Falls back to read_only when no group matches
    or the map is empty / invalid.
    """
    if not group_role_map_json or group_role_map_json.strip() in ("", "{}"):
        return default_scopes_for_role("read_only")

    try:
        group_role_map: dict[str, str] = json.loads(group_role_map_json)
    except json.JSONDecodeError:
        logger.warning("SSO group_role_map is not valid JSON — defaulting to read_only")
        return default_scopes_for_role("read_only")

    for group in groups:
        role = group_role_map.get(group)
        if role:
            logger.debug("SSO group '%s' mapped to role '%s'", group, role)
            return default_scopes_for_role(role)

    logger.debug("SSO user has no matching groups in map; groups=%s — defaulting to read_only", groups)
    return default_scopes_for_role("read_only")
