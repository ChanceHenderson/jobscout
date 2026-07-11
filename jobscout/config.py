"""Secrets/config file handling.

Credentials live in `secrets.json` next to the database (project root by
default), which is gitignored. Environment variables still win when set,
so nothing breaks for anyone who already exported them.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

def secrets_path() -> Path:
    return Path(os.environ.get("JOBSCOUT_SECRETS", "secrets.json"))


def load_secrets() -> dict:
    path = secrets_path()
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def get_secret(section: str, key: str, env_var: str = "",
               default: str = "") -> str:
    """Env var (if set) beats the file; file beats the default."""
    if env_var and os.environ.get(env_var):
        return os.environ[env_var]
    return str(load_secrets().get(section, {}).get(key, "") or default)
