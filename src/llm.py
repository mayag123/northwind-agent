"""Connection to the language model.

Changing the model or the provider is a config change, not a code change: everything about a
model (provider URL, model id, which key it needs) lives in ``config/models.yaml``. This module
only reads that file, finds the right API key and builds an OpenAI-compatible client.

The key itself is never written in code, never printed and never logged. It comes from the
local ``.env`` file or, on Streamlit Community Cloud, from the app's Secrets.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
DOTENV_PATH = ROOT / ".env"
REQUIRED_FIELDS = ("base_url", "model", "api_key_env")


class MissingKeyError(RuntimeError):
    """The API key a model needs was not found in the environment, .env or Streamlit Secrets."""


def load_models(path: str | Path = "config/models.yaml") -> tuple[str, dict[str, dict]]:
    """Returns (default_key, {model_key: config_dict}). Raises ValueError on a malformed file."""
    p = Path(path)
    # A relative path is looked up from the current folder first, then from the project root,
    # so the app and the evaluation work no matter which folder they are started from.
    if not p.is_absolute() and not p.is_file():
        p = ROOT / p
    if not p.is_file():
        raise ValueError(f"models file not found: {path}")

    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"models file is not valid YAML: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("models file must be a mapping with 'default' and 'models'")
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("models file has no 'models' section")
    default = data.get("default")
    if not isinstance(default, str) or not default:
        raise ValueError("models file has no 'default' model")
    if default not in models:
        raise ValueError(f"default model '{default}' is not listed under 'models'")

    configs: dict[str, dict] = {}
    for key, cfg in models.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"model '{key}' must be a mapping")
        missing = [f for f in REQUIRED_FIELDS if not cfg.get(f)]
        if missing:
            raise ValueError(f"model '{key}' is missing: {', '.join(missing)}")
        # Copy, and fill in the two optional fields so callers never have to check for them.
        configs[key] = {"label": key, "temperature": 0, **cfg}
    return default, configs


def _key_from_streamlit_secrets(env_name: str) -> str:
    """The key from st.secrets, or "" when Streamlit is not running or has no such secret."""
    try:
        from streamlit import runtime

        if not runtime.exists():  # plain Python (tests, evaluation): there are no secrets
            return ""
        import streamlit as st

        return str(st.secrets.get(env_name, "") or "")
    except Exception:  # no secrets file, or streamlit missing: treat as "not found"
        return ""


def get_api_key(env_name: str) -> str:
    """Reads the key: os.environ first (load .env with python-dotenv), then st.secrets if
    streamlit is running. Raises MissingKeyError with a clear Hebrew message if not found.
    Never prints or logs the key."""
    # override=False: a variable that is already set in the environment wins over .env.
    load_dotenv(DOTENV_PATH, override=False)
    key = os.environ.get(env_name, "").strip()
    if not key:
        key = _key_from_streamlit_secrets(env_name).strip()
    if not key:
        # The message names the variable, never a value.
        raise MissingKeyError(
            f"חסר מפתח API: {env_name}. "
            "יש להוסיף אותו לקובץ .env (במחשב) או ל-Secrets של Streamlit (בענן)."
        )
    return key


def make_client(cfg: dict) -> OpenAI:
    """OpenAI-compatible client for cfg['base_url'] with the key from cfg['api_key_env']."""
    for field in ("base_url", "api_key_env"):
        if not cfg.get(field):
            raise ValueError(f"model config is missing: {field}")
    return OpenAI(
        base_url=cfg["base_url"],
        api_key=get_api_key(cfg["api_key_env"]),
        # The agent loop decides how to retry a rate limit (spec 4.2: wait once, then stop),
        # so the SDK must not retry on its own in the background.
        max_retries=0,
        timeout=60,
    )
