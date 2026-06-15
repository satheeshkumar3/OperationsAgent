from __future__ import annotations

import re

ACCOUNT_ID_PATTERN = re.compile(r"\b(?:account|customer|id)[^\d]*(\d+)", re.IGNORECASE)
