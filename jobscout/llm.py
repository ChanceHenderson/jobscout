"""Local LLM access via Ollama.

One small client, used by the judge (rubric scoring) and the learner
(reason summarization). Settings live in secrets.json under "ollama"
(host/model), with OLLAMA_HOST / JOBSCOUT_OLLAMA_MODEL env overrides.

Tuned for the user's RTX 3090: thinking disabled and num_ctx capped at
8192 — the 32k default makes qwen3:14b spill out of VRAM and crawl.
Structured output is enforced with a JSON schema, so responses parse or
raise; callers decide whether the LLM is required or optional.
"""
from __future__ import annotations

import json

import requests

from .config import get_secret

DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:14b"
NUM_CTX = 8192


class OllamaError(RuntimeError):
    """Ollama unreachable, errored, or returned unparseable output."""


class OllamaClient:
    def __init__(self, host: str = "", model: str = "",
                 timeout: float = 300.0):
        self.host = (host or get_secret("ollama", "host", "OLLAMA_HOST",
                                        DEFAULT_HOST)).rstrip("/")
        self.model = model or get_secret("ollama", "model",
                                         "JOBSCOUT_OLLAMA_MODEL",
                                         DEFAULT_MODEL)
        self.timeout = timeout

    def available(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/version", timeout=3)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def chat_json(self, prompt: str, schema: dict,
                  temperature: float = 0.2) -> dict:
        """One user turn → schema-conforming dict."""
        try:
            resp = requests.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                    "format": schema,
                    "options": {"temperature": temperature,
                                "num_ctx": NUM_CTX},
                },
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            raise OllamaError(
                f"Ollama unreachable at {self.host} — is it running?") from e
        if resp.status_code != 200:
            raise OllamaError(
                f"Ollama returned {resp.status_code}: {resp.text[:300]}")
        try:
            return json.loads(resp.json()["message"]["content"])
        except (KeyError, ValueError) as e:
            raise OllamaError(f"unparseable Ollama response: {e}") from e
