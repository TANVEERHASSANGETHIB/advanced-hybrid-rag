"""LLM helper (Claude through the Anthropic API). Returns None when no API key
or package is available so the rest of the pipeline can fall back."""
import os

_client = None
MODEL = os.getenv("RAG_MODEL", "claude-opus-5-5")


def get_client():
    global _client
    if _client is not None:
        return _client
    if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    _client = anthropic.Anthropic()
    return _client


def complete(system, user, max_tokens=2000):
    client = get_client()
    if client is None:
        return None
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        return None
    return "".join(b.text for b in response.content if b.type == "text").strip()
