"""Claude through Anthropic's Message Batches API (POST /v1/messages/batches), with the official `anthropic` SDK.

Each module under eval/frontier/ offers the same 6 names: PROVIDER, KEY_ENV, make_client, build_request, submit,
poll, fetch (and parse_result, which fetch uses and the tests call directly). The SDK is imported only inside
make_client, so this module imports without it.

Results arrive in any order and are matched by custom_id, never by position. Only text blocks make up the answer:
thinking blocks, which Claude Opus 5.5 always returns, carry no reasoning text by default and never count.
"""

from __future__ import annotations

from eval.frontier.common import Preset

PROVIDER = "anthropic"
KEY_ENV = "ANTHROPIC_API_KEY"
FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "refusal"}


def make_client(api_key: str):
    import anthropic

    return anthropic.Anthropic(api_key=api_key)


def build_request(item: dict, preset: Preset, max_tokens: int) -> dict:
    """One batch request: the frozen system and user text, the preset's settings, and no sampling parameters."""
    params = {
        "model": preset.model,
        "max_tokens": max_tokens,
        "system": item["system"],
        "messages": [{"role": "user", "content": item["user"]}],
        **preset.settings,
    }
    return {"custom_id": item["custom_id"], "params": params}


def submit(client, requests: list[dict]) -> str:
    batch = client.messages.batches.create(requests=requests)
    return batch.id


def poll(client, batch_id: str) -> dict:
    """{"state": "running" or "ended", "counts": {...}}."""
    batch = client.messages.batches.retrieve(batch_id)
    counts = batch.request_counts
    return {
        "state": "ended" if batch.processing_status == "ended" else "running",
        "provider_status": batch.processing_status,
        "counts": {k: getattr(counts, k, None) for k in ("processing", "succeeded", "errored", "canceled", "expired")},
    }


def parse_result(entry) -> dict:
    """One batch result as {custom_id, text, finish_reason, input_tokens, output_tokens, model_version, error}."""
    out = {
        "custom_id": entry.custom_id,
        "text": "",
        "finish_reason": None,
        "input_tokens": None,
        "output_tokens": None,
        "model_version": None,
        "error": None,
    }
    result = entry.result
    if result.type != "succeeded":
        detail = getattr(getattr(getattr(result, "error", None), "error", None), "message", None)
        out["error"] = f"{result.type}: {detail}" if detail else result.type
        return out
    msg = result.message
    out["text"] = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
    out["finish_reason"] = FINISH.get(msg.stop_reason, msg.stop_reason)
    out["input_tokens"] = getattr(msg.usage, "input_tokens", None)
    out["output_tokens"] = getattr(msg.usage, "output_tokens", None)
    out["model_version"] = msg.model
    return out


def fetch(client, batch_id: str) -> list[dict]:
    return [parse_result(entry) for entry in client.messages.batches.results(batch_id)]
