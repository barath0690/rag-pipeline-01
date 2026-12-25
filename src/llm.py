"""
Single place for all chat-LLM calls, so every stage (generation, citation
judge, completeness, reranker, eval) honours LLM_PROVIDER. Previously only
generation did; everything else hard-coded OpenAI and crashed if you only
had an Anthropic key.

Embeddings still use OpenAI (see src/indexing/embeddings.py).
"""
import json
import re
from typing import List, Optional

from src.config import settings


def chat(messages: List[dict], temperature: float = 0.0, max_tokens: int = 1024,
         json_mode: bool = False) -> str:
    if settings.LLM_PROVIDER == "anthropic":
        return _chat_anthropic(messages, temperature, max_tokens, json_mode)
    return _chat_openai(messages, temperature, max_tokens, json_mode)


def _chat_openai(messages, temperature, max_tokens, json_mode) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)
    kwargs = {}
    if json_mode and not settings.USING_OPENROUTER:
        kwargs["response_format"] = {"type": "json_object"}
    elif json_mode:
        messages = messages + [{"role": "user", "content": "Reply with a single valid JSON object only."}]
    resp = client.chat.completions.create(
        model=settings.GENERATION_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs,
    )
    return resp.choices[0].message.content or ""


def _chat_anthropic(messages, temperature, max_tokens, json_mode) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    if json_mode:
        system += "\n\nRespond with a single valid JSON object and nothing else."
    user_msgs = [m for m in messages if m["role"] != "system"]
    resp = client.messages.create(
        model=settings.GENERATION_MODEL,
        system=system or anthropic.NOT_GIVEN,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=user_msgs,
    )
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def chat_json(prompt: str, max_tokens: int = 512) -> dict:
    """Send one user prompt, parse the reply as JSON (tolerates ```json fences)."""
    text = chat([{"role": "user", "content": prompt}], temperature=0.0,
                max_tokens=max_tokens, json_mode=True)
    return parse_json(text)


def parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}
