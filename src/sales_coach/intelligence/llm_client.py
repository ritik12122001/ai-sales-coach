"""Shared helper for OpenAI-compatible (including Groq) structured JSON LLM calls."""

from __future__ import annotations

import json
import re
from typing import Any


def resolve_llm_target(openai_base_url: str = "", openai_model: str = "", api_key: str = "") -> tuple[str, str, str]:
    """Resolve base URL, model identifier, and human-readable provider tag."""
    default_base = "https://api.groq.com/openai/v1" if api_key.strip().startswith("gsk_") else "https://api.openai.com/v1"
    base = (openai_base_url or default_base).rstrip("/")
    is_groq = "groq.com" in base.lower()
    model = openai_model.strip() or ("openai/gpt-oss-120b" if is_groq else "gpt-4o-mini")
    label = f"groq:{model}" if is_groq else f"openai:{model}"
    return base, model, label


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse strict JSON object from model output, stripping optional code fences."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expected top-level JSON object from LLM response.")
    return data


def call_openai_json(
    prompt: str,
    api_key: str,
    base_url: str = "",
    model: str = "",
    timeout: float = 45.0,
) -> tuple[dict[str, Any], str]:
    """Execute an OpenAI/Groq chat completion expecting a JSON object."""
    import httpx

    base, resolved_model, provider_label = resolve_llm_target(base_url, model, api_key=api_key)
    candidates = [(resolved_model, provider_label)]
    if "groq.com" in base.lower() and resolved_model == "openai/gpt-oss-120b":
        candidates.append(("openai/gpt-oss-20b", "groq:openai/gpt-oss-20b"))

    last_exc: Exception | None = None
    with httpx.Client(timeout=timeout) as client:
        for cand_model, cand_label in candidates:
            resp = client.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": cand_model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            if resp.status_code == 429 and cand_model != candidates[-1][0]:
                last_exc = httpx.HTTPStatusError("429 Too Many Requests", request=resp.request, response=resp)
                continue
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return parse_json_payload(content), cand_label

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No LLM model candidates succeeded.")
