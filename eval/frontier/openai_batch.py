"""GPT models through OpenAI's Batch API on the Responses endpoint (POST /v1/responses), with the official `openai` SDK.

Each module under eval/frontier/ offers the same 6 names: PROVIDER, KEY_ENV, make_client, build_request, submit,
poll, fetch (and parse_result, which fetch uses and the tests call directly). The SDK is imported only inside
make_client, so this module imports without it.

A batch is a JSONL file of requests, uploaded first and then named in the batch; one file holds one model. The
answers come back as 2 more files: the output file for requests that got a 200, and the error file for the rest.
Lines arrive in any order and are matched by custom_id, never by position. Only output_text parts of message items
make up the answer: reasoning items carry no answer text and never count.
"""

from __future__ import annotations

import json

from eval.frontier.common import Preset

PROVIDER = "openai"
KEY_ENV = "OPENAI_API_KEY"
ENDPOINT = "/v1/responses"
ENDED = {"completed", "failed", "expired", "cancelled"}


def make_client(api_key: str):
    import openai

    return openai.OpenAI(api_key=api_key)


def build_request(item: dict, preset: Preset, max_tokens: int) -> dict:
    """One batch line: the frozen system and user text, the preset's settings, and no sampling parameters."""
    body = {
        "model": preset.model,
        "instructions": item["system"],
        "input": item["user"],
        "max_output_tokens": max_tokens,
        **preset.settings,
    }
    return {"custom_id": item["custom_id"], "method": "POST", "url": ENDPOINT, "body": body}


def submit(client, requests: list[dict]) -> str:
    """Upload the requests as one JSONL file, then start a batch on it with the 24-hour window."""
    models = {r["body"]["model"] for r in requests}
    if len(models) != 1:
        raise ValueError(f"an OpenAI batch file holds exactly one model, got {sorted(models)}")
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests).encode("utf-8")
    uploaded = client.files.create(file=("batch.jsonl", data), purpose="batch")
    batch = client.batches.create(input_file_id=uploaded.id, endpoint=ENDPOINT, completion_window="24h")
    return batch.id


def poll(client, batch_id: str) -> dict:
    """{"state": "running" or "ended", "provider_status": ..., "counts": {...}}."""
    batch = client.batches.retrieve(batch_id)
    counts = batch.request_counts
    status = {
        "state": "ended" if batch.status in ENDED else "running",
        "provider_status": batch.status,
        "counts": {k: getattr(counts, k, None) for k in ("total", "completed", "failed")},
    }
    # A batch that fails its upfront check has no output file; the reason is only here.
    errors = getattr(getattr(batch, "errors", None), "data", None) or []
    if errors:
        status["errors"] = [_error_text(getattr(e, "__dict__", e)) for e in errors]
    return status


def _error_text(error) -> str | None:
    """A readable error from a dict such as {"code": ..., "message": ...}, or from any other value."""
    if not error:
        return None
    if isinstance(error, dict):
        code, message = error.get("code"), error.get("message")
        if code and message:
            return f"{code}: {message}"
        return str(message or code or error)
    return str(error)


def parse_result(line: dict) -> dict:
    """One output- or error-file line as {custom_id, text, finish_reason, input_tokens, output_tokens,
    model_version, error}. output_tokens includes the reasoning tokens."""
    out = {
        "custom_id": line.get("custom_id"),
        "text": "",
        "finish_reason": None,
        "input_tokens": None,
        "output_tokens": None,
        "model_version": None,
        "error": None,
    }
    response = line.get("response") or {}
    body = response.get("body") or {}
    status_code = response.get("status_code")
    if line.get("error") or status_code != 200:
        detail = _error_text(line.get("error")) or _error_text(body.get("error"))
        prefix = f"HTTP {status_code}" if status_code is not None else "error"
        out["error"] = f"{prefix}: {detail}" if detail else prefix
        return out
    out["text"] = "".join(
        part.get("text") or ""
        for item in body.get("output") or []
        if item.get("type") == "message"
        for part in item.get("content") or []
        if part.get("type") == "output_text"
    )
    status = body.get("status")
    reason = (body.get("incomplete_details") or {}).get("reason")
    if status == "completed":
        out["finish_reason"] = "stop"
    elif status == "incomplete" and reason == "max_output_tokens":
        out["finish_reason"] = "length"
    else:
        out["finish_reason"] = reason or status
    usage = body.get("usage") or {}
    out["input_tokens"] = usage.get("input_tokens")
    out["output_tokens"] = usage.get("output_tokens")
    out["model_version"] = body.get("model")
    return out


def _lines(client, file_id: str | None) -> list[dict]:
    if not file_id:
        return []
    text = client.files.content(file_id).text
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def fetch(client, batch_id: str) -> list[dict]:
    """Every answer from the output file and every failure from the error file, one per custom_id."""
    batch = client.batches.retrieve(batch_id)
    results: dict[str, dict] = {}
    for line in _lines(client, batch.output_file_id) + _lines(client, getattr(batch, "error_file_id", None)):
        parsed = parse_result(line)
        results[parsed["custom_id"]] = parsed
    return list(results.values())
