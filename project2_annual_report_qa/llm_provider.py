from __future__ import annotations

import json
import logging
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

logger = logging.getLogger(__name__)

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
    "ollama": "llama3.2",
    "free": "openai",
}

_GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
)

_API_KEY_ENV_MAP = {
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


class LLMProvider(ABC):
    """Provider-agnostic interface decoupling core Q&A logic from specific LLM SDKs."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        """Return a JSON string generated strictly from extracted text context."""


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str, model_name: str) -> None:
        from openai import OpenAI

        self.provider_name = "openai"
        self.model_name = model_name
        self._client = OpenAI(api_key=api_key)

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model_name,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or "{}"


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model_name: str) -> None:
        from google import genai
        from google.genai import types

        self.provider_name = "gemini"
        self.model_name = model_name
        self._client = genai.Client(api_key=api_key)
        self._types = types

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        candidates = [self.model_name]
        if is_auto_free_fallback_enabled():
            for m in _GEMINI_FALLBACK_MODELS:
                if m not in candidates:
                    candidates.append(m)

        last_exc: Exception | None = None
        for candidate in candidates:
            try:
                response = self._client.models.generate_content(
                    model=candidate,
                    contents=user_prompt,
                    config=self._types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                self.model_name = candidate
                return response.text or "{}"
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if is_auto_free_fallback_enabled() and any(
                    marker in msg
                    for marker in ("429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND", "503", "UNAVAILABLE", "500", "504")
                ):
                    logger.warning("Gemini model %s unavailable (%s); trying fallback.", candidate, msg.splitlines()[0])
                    continue
                raise

        if is_auto_free_fallback_enabled():
            logger.warning("All Gemini fallback models exhausted; routing to FreeFallbackProvider.")
            free = FreeFallbackProvider()
            out = free.generate_json(system_prompt, user_prompt)
            self.provider_name = free.provider_name
            self.model_name = free.model_name
            return out

        assert last_exc is not None
        raise last_exc


class AnthropicProvider(LLMProvider):
    def __init__(self, api_key: str, model_name: str) -> None:
        from anthropic import Anthropic

        self.provider_name = "anthropic"
        self.model_name = model_name
        self._client = Anthropic(api_key=api_key)

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.messages.create(
            model=self.model_name,
            max_tokens=2048,
            temperature=0.0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text_parts = [
            block.text for block in response.content if getattr(block, "type", "") == "text"
        ]
        return "\n".join(text_parts).strip() or "{}"


def _extract_valid_json_text(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        json.loads(cleaned, strict=False)
        return cleaned
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError("Response did not contain a valid JSON object.")
        json.loads(match.group(0), strict=False)
        return match.group(0)


class OllamaProvider(LLMProvider):
    """Keyless local LLM adapter via Ollama REST API."""

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.provider_name = "ollama"
        self.model_name = (
            (model_name or os.getenv("OLLAMA_MODEL", "")).strip() or DEFAULT_MODELS["ollama"]
        )
        self.base_url = (
            (base_url or os.getenv("OLLAMA_BASE_URL", "")).strip() or "http://127.0.0.1:11434"
        ).rstrip("/")

    def available_model(self) -> str | None:
        try:
            with httpx.Client(timeout=1.5, trust_env=False) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                if resp.status_code != 200:
                    return None
                models = [
                    str(item.get("name", "")).strip()
                    for item in resp.json().get("models", [])
                    if isinstance(item, dict) and item.get("name")
                ]
                if not models:
                    return None
                for m in models:
                    if m == self.model_name or m.startswith(f"{self.model_name}:"):
                        return m
                return models[0]
        except Exception:
            return None

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        chosen_model = self.available_model() or self.model_name
        self.model_name = chosen_model
        with httpx.Client(timeout=60.0, trust_env=False) as client:
            resp = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": chosen_model,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.0},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
            return _extract_valid_json_text(content)


class PollinationsFreeProvider(LLMProvider):
    """Keyless public OpenAI-compatible REST adapter for zero-key environments."""

    def __init__(
        self,
        model_name: str | None = None,
        endpoint_url: str | None = None,
    ) -> None:
        self.provider_name = "free"
        self.model_name = (
            (model_name or os.getenv("FREE_LLM_MODEL", "")).strip() or DEFAULT_MODELS["free"]
        )
        self.endpoint_url = (
            (endpoint_url or os.getenv("FREE_LLM_URL", "")).strip()
            or "https://text.pollinations.ai/openai"
        )

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        resp = httpx.post(
            self.endpoint_url,
            json={
                "model": self.model_name,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=35.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        reported_model = payload.get("model")
        if reported_model:
            self.model_name = f"pollinations/{reported_model}"
        content = payload["choices"][0]["message"]["content"]
        return _extract_valid_json_text(content)


class LocalExtractiveProvider(LLMProvider):
    """Deterministic offline fallback extracting verbatim lines from retrieved context."""

    _STOP = {
        "the", "is", "are", "was", "were", "what", "which", "who", "where", "when",
        "how", "why", "in", "on", "at", "of", "for", "to", "from", "by", "with",
        "about", "and", "or", "an", "a", "as", "be", "this", "that", "it", "did",
        "does", "do", "vs", "versus", "tell", "me", "give", "show", "company",
    }

    def __init__(self) -> None:
        self.provider_name = "free"
        self.model_name = "local-extractive"

    @classmethod
    def _terms(cls, text: str) -> set[str]:
        normalized = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
        return {
            tok
            for tok in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", normalized)
            if len(tok) > 1 and tok not in cls._STOP
        }

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        q_match = re.search(r"QUESTION:\s*(.*?)\n\s*EXTRACTED ANNUAL REPORT CONTEXT:", user_prompt, re.DOTALL)
        question = q_match.group(1).strip() if q_match else ""
        context_text = user_prompt[q_match.end() :] if q_match else user_prompt
        q_terms = self._terms(question)

        if not q_terms:
            return json.dumps(
                {
                    "found": False,
                    "answer": "Information not found in the provided document",
                    "citations": [],
                }
            )

        block_re = re.compile(
            r"---\s*\[Page\s+(\d+)\s*\|\s*Section:\s*(.*?)\s*\|\s*Type:\s*(\w+)\]\s*---\s*(.*?)(?=(?:\n---\s*\[Page\s+\d+\s*\|)|\Z)",
            re.DOTALL,
        )

        best_hits: list[tuple[float, int, str, str, str]] = []

        for m in block_re.finditer(context_text):
            page_num = int(m.group(1))
            section = m.group(2).strip()
            block_type = m.group(3).strip().lower()
            body = m.group(4).strip()
            sec_terms = self._terms(section)

            body_lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
            table_header = ""
            table_sep = ""
            header_terms: set[str] = set()
            if block_type == "table":
                for idx_l, ln in enumerate(body_lines[:-1]):
                    if ln.startswith("|") and re.match(r"^\|[\s\-:|]+\|$", body_lines[idx_l + 1]):
                        table_header = ln
                        table_sep = body_lines[idx_l + 1]
                        header_terms = self._terms(ln)
                        break

            for line in body_lines:
                if re.match(r"^\|[\s\-:|]+\|$", line) or line == table_header:
                    continue
                line_terms = self._terms(line)
                line_overlap = q_terms & line_terms
                if not line_overlap:
                    continue
                combined_overlap = q_terms & (line_terms | header_terms)
                coverage = len(combined_overlap) / len(q_terms)
                sec_bonus = 0.15 if (q_terms & sec_terms) else 0.0
                num_bonus = 0.1 if re.search(r"\d", line) else 0.0
                score = coverage + sec_bonus + num_bonus

                excerpt = (
                    f"{table_header}\n{table_sep}\n{line}"
                    if table_header and line.startswith("|")
                    else line
                )
                best_hits.append((score, page_num, section, line, excerpt))

        min_required = 0.45 if len(q_terms) >= 2 else 0.99
        best_hits.sort(key=lambda item: item[0], reverse=True)
        strong = [h for h in best_hits if h[0] >= min_required][:2]

        if not strong:
            return json.dumps(
                {
                    "found": False,
                    "answer": "Information not found in the provided document",
                    "citations": [],
                }
            )

        summary_lines = [h[3] for h in strong]
        citations = [
            {"page_number": page_num, "section": section, "excerpt": excerpt}
            for _, page_num, section, _, excerpt in strong
        ]
        return json.dumps(
            {
                "found": True,
                "answer": "Extracted matching disclosures (free local fallback — no API key configured):\n"
                + "\n".join(summary_lines),
                "citations": citations,
            }
        )


class FreeFallbackProvider(LLMProvider):
    """
    Keyless free-tier router:
      1. Local Ollama (if running)
      2. Free keyless REST LLM (Pollinations OpenAI-compatible endpoint)
      3. Deterministic local extractive fallback (works completely offline)
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.provider_name = "free"
        self.model_name = (model_name or "").strip() or "auto-free"

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        ollama = OllamaProvider()
        if ollama.available_model():
            try:
                out = ollama.generate_json(system_prompt, user_prompt)
                self.provider_name = "ollama"
                self.model_name = ollama.model_name
                return out
            except Exception as exc:
                logger.warning("Local Ollama failed, falling back to Pollinations: %s", exc)

        pollinations = PollinationsFreeProvider(
            model_name=self.model_name if self.model_name != "auto-free" else None
        )
        try:
            out = pollinations.generate_json(system_prompt, user_prompt)
            self.provider_name = "free"
            self.model_name = pollinations.model_name
            return out
        except Exception as exc:
            logger.warning("Pollinations free LLM unavailable (%s); using local extractive fallback.", exc)

        local = LocalExtractiveProvider()
        out = local.generate_json(system_prompt, user_prompt)
        self.provider_name = "free"
        self.model_name = local.model_name
        return out


def is_auto_free_fallback_enabled() -> bool:
    return os.getenv("AUTO_FREE_FALLBACK", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def resolve_provider_status(provider_override: str | None = None) -> dict[str, Any]:
    """Return active provider/model metadata without making network requests."""
    raw = (
        provider_override
        if provider_override is not None and provider_override.strip()
        else os.getenv("LLM_PROVIDER", "gemini")
    )
    configured = raw.strip().lower()
    if configured not in DEFAULT_MODELS:
        return {"provider": configured, "model": "unsupported", "free_fallback": False}

    model_override = os.getenv("LLM_MODEL", "").strip()
    if configured == "free":
        return {
            "provider": "free",
            "model": model_override or "ollama / pollinations / local",
            "free_fallback": False,
        }
    if configured == "ollama":
        return {
            "provider": "ollama",
            "model": model_override or os.getenv("OLLAMA_MODEL", "").strip() or DEFAULT_MODELS["ollama"],
            "free_fallback": False,
        }

    key_var = _API_KEY_ENV_MAP[configured]
    has_key = bool(os.getenv(key_var, "").strip())
    if has_key:
        return {
            "provider": configured,
            "model": model_override or DEFAULT_MODELS[configured],
            "free_fallback": False,
        }

    if is_auto_free_fallback_enabled() and not (provider_override and provider_override.strip()):
        return {
            "provider": "free",
            "model": "auto-free (no API key)",
            "free_fallback": True,
        }

    return {
        "provider": configured,
        "model": f"{model_override or DEFAULT_MODELS[configured]} (key missing)",
        "free_fallback": False,
    }


def get_llm_provider(
    provider_override: str | None = None,
    model_override: str | None = None,
) -> LLMProvider:
    """Instantiate an LLMProvider adapter from config flags or .env variables."""
    explicit_override = bool(provider_override and provider_override.strip())
    provider = (
        (provider_override if explicit_override else os.getenv("LLM_PROVIDER", "gemini"))
        .strip()
        .lower()
    )
    if provider not in DEFAULT_MODELS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER='{provider}'. Choose from: {', '.join(DEFAULT_MODELS)}."
        )

    raw_model = model_override if model_override is not None else os.getenv("LLM_MODEL", "")
    model_name = raw_model.strip() or DEFAULT_MODELS[provider]

    if provider == "free":
        return FreeFallbackProvider(model_name=raw_model.strip() or None)

    if provider == "ollama":
        return OllamaProvider(model_name=raw_model.strip() or None)

    key_var = _API_KEY_ENV_MAP[provider]
    api_key = os.getenv(key_var, "").strip()
    if not api_key:
        if is_auto_free_fallback_enabled() and not explicit_override:
            logger.info(
                "%s is not set; routing to keyless FreeFallbackProvider (AUTO_FREE_FALLBACK=true).",
                key_var,
            )
            return FreeFallbackProvider()
        raise ValueError(
            f"{key_var} is required when LLM_PROVIDER={provider} "
            "(or choose 'free' / set AUTO_FREE_FALLBACK=true for zero-key mode)."
        )

    if provider == "openai":
        return OpenAIProvider(api_key=api_key, model_name=model_name)
    if provider == "gemini":
        return GeminiProvider(api_key=api_key, model_name=model_name)
    return AnthropicProvider(api_key=api_key, model_name=model_name)
