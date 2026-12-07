"""Provider-agnostic JSON LLM wrapper (PLAN.md §7, "LLM provider").

    llm = get_llm()
    if llm.available:
        data = llm.call_json(prompt)     # dict, or raises LLMError

Providers:
    none           never calls a model; `available` is False and call_json raises LLMUnavailable.
    replay         serves recorded responses from the cache file only; a miss raises LLMUnavailable.
    openai_compat  POSTs to {base_url}/chat/completions, caches every parsed response.

Callers treat LLMError (including LLMUnavailable) as "use the rule-based fallback".
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import httpx

from . import config

DEFAULT_CACHE = config.DATA_DIR / "llm_cache.json"
PROVIDERS = ("none", "replay", "openai_compat")


class LLMError(Exception):
    """The model could not produce a usable JSON answer."""


class LLMUnavailable(LLMError):
    """No model is configured, or a replay-only cache has no entry for this prompt."""


def prompt_key(prompt: str, model: str = "") -> str:
    return hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()


def parse_json(text: str) -> dict:
    """Extract one JSON object from model output (tolerates code fences and chatter)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMError(f"no JSON object in model output: {text[:120]!r}")
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError as e:
            raise LLMError(f"malformed JSON in model output: {e}") from e
    if not isinstance(data, dict):
        raise LLMError(f"expected a JSON object, got {type(data).__name__}")
    return data


class LLM:
    def __init__(self, provider: str = "none", *, base_url: str = "", api_key: str = "",
                 model: str = "", cache_path: Path | str | None = None,
                 client: httpx.Client | None = None, timeout: float = 30.0):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown LLM provider {provider!r}; expected one of {PROVIDERS}")
        if provider == "openai_compat" and not (base_url and model):
            raise ValueError("openai_compat needs LLM_BASE_URL and LLM_MODEL")
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.cache_path = Path(cache_path) if cache_path else DEFAULT_CACHE
        self._client = client
        self._timeout = timeout
        self._cache: dict[str, dict] | None = None
        self.calls = 0   # live HTTP calls made (tests and the UI mode indicator use this)

    @property
    def available(self) -> bool:
        return self.provider != "none"

    @property
    def mode(self) -> str:
        return {"none": "none", "replay": "replay", "openai_compat": "live"}[self.provider]

    # -- cache -----------------------------------------------------------
    def _load(self) -> dict[str, dict]:
        if self._cache is None:
            try:
                self._cache = json.loads(self.cache_path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                self._cache = {}
        return self._cache

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._load(), indent=2, sort_keys=True))

    # -- public ----------------------------------------------------------
    def call_json(self, prompt: str) -> dict:
        if self.provider == "none":
            raise LLMUnavailable("no LLM configured (LLM_PROVIDER=none)")
        key = prompt_key(prompt, self.model)
        cached = self._load().get(key)
        if cached is not None:
            return cached
        if self.provider == "replay":
            raise LLMUnavailable("prompt not in replay cache")
        data = self._call_live(prompt)
        self._load()[key] = data
        self._save()
        return data

    # -- live ------------------------------------------------------------
    def _call_live(self, prompt: str) -> dict:
        last: Exception | None = None
        for _ in range(2):   # one retry on malformed JSON or a transient failure
            try:
                return parse_json(self._chat(prompt))
            except LLMError as e:
                last = e
        raise LLMError(f"model failed twice: {last}") from last

    def _chat(self, prompt: str) -> str:
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        client = self._client or httpx.Client(timeout=self._timeout)
        self.calls += 1
        try:
            r = client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise LLMError(f"request failed: {e}") from e
        finally:
            if self._client is None:
                client.close()


def get_llm(env: dict | None = None, **overrides) -> LLM:
    """Build an LLM from environment variables (loads .env if python-dotenv is present)."""
    if env is None:
        try:
            from dotenv import load_dotenv
            load_dotenv(config.ROOT / ".env")
        except ImportError:
            pass
        env = os.environ
    return LLM(
        provider=env.get("LLM_PROVIDER", "none") or "none",
        base_url=env.get("LLM_BASE_URL", ""),
        api_key=env.get("LLM_API_KEY", ""),
        model=env.get("LLM_MODEL", ""),
        cache_path=env.get("LLM_CACHE_PATH") or None,
        **overrides,
    )
