"""Gemini through Google's Batch API (aistudio.google.com/docs/batch-api), with the official `google-genai` SDK.

Each module under eval/frontier/ offers the same 6 names: PROVIDER, KEY_ENV, make_client, build_request, submit,
poll, fetch (and parse_result, which fetch uses and the tests call directly). The SDK is imported only inside
make_client and submit, so this module imports without it.

I send the batch as an uploaded JSONL file rather than inline: a full run is 2,240 requests, which is large for one
inline call. Each line carries the request's custom_id as its "key", and results are matched by that key, never by
position. Only non-thought text parts make up the answer; thinking tokens still bill as output, so output_tokens
adds them to the answer tokens.

Unconfirmed until a live run: the docs confirm generation_config inside each line's request, but system_instruction
at the top level of request is the REST shape, and the exact layout of an output line is not documented, so
parse_result accepts camelCase and snake_case keys alike.
"""

from __future__ import annotations

import json
import os
import tempfile

from eval.frontier.common import Preset, custom_id

PROVIDER = "google"
KEY_ENV = "GEMINI_API_KEY"
FINISH = {"STOP": "stop", "MAX_TOKENS": "length"}
# Every state after which a job changes no more. PARTIALLY_SUCCEEDED is in the SDK's JobState though not the docs.
ENDED = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
}


def make_client(api_key: str):
    from google import genai

    return genai.Client(api_key=api_key)


def build_request(item: dict, preset: Preset, max_tokens: int) -> dict:
    """One JSONL line: the custom_id as "key", the frozen system and user text, the preset's settings, and no
    sampling parameters. "model" rides along for submit, which strips it before writing the line."""
    request = {
        "contents": [{"role": "user", "parts": [{"text": item["user"]}]}],
        "system_instruction": {"parts": [{"text": item["system"]}]},
        "generation_config": {"max_output_tokens": max_tokens, **preset.settings},
    }
    return {"key": item["custom_id"], "model": preset.model, "request": request}


def to_jsonl(requests: list[dict]) -> str:
    return "".join(json.dumps({"key": r["key"], "request": r["request"]}, ensure_ascii=False) + "\n" for r in requests)


def submit(client, requests: list[dict]) -> str:
    """Upload the requests as a JSONL file and start one batch job on it; returns the job name (batches/...)."""
    models = {r["model"] for r in requests}
    if len(models) != 1:
        raise ValueError(f"a batch runs one model, got {sorted(models)}")
    model = models.pop()
    from google.genai import types

    fd, path = tempfile.mkstemp(suffix=".jsonl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(to_jsonl(requests))
        uploaded = client.files.upload(
            file=path, config=types.UploadFileConfig(display_name="abstain-sql-batch", mime_type="jsonl")
        )
    finally:
        os.remove(path)
    job = client.batches.create(model=model, src=uploaded.name, config={"display_name": "abstain-sql-batch"})
    return job.name


def _state_name(state) -> str:
    return str(getattr(state, "name", state))


def poll(client, name: str) -> dict:
    """{"state": "running" or "ended", "counts": {...}}. The Gemini API reports no per-request counts through the
    SDK, so counts is empty unless the job carries completion_stats."""
    job = client.batches.get(name=name)
    status = _state_name(job.state)
    stats = getattr(job, "completion_stats", None)
    counts = {}
    if stats is not None:
        counts = {k: getattr(stats, k, None) for k in ("successful_count", "failed_count", "incomplete_count")}
    return {"state": "ended" if status in ENDED else "running", "provider_status": status, "counts": counts}


def _get(obj, *names):
    """The first present key among names (camelCase and snake_case spellings of one field)."""
    if not isinstance(obj, dict):
        return None
    for n in names:
        if obj.get(n) is not None:
            return obj[n]
    return None


def _as_dict(obj):
    if obj is None or isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", exclude_none=True)
    return dict(obj)


def parse_result(entry, key: str | None = None) -> dict:
    """One output line ({"key", "response"} or {"key", "error"}) as {custom_id, text, finish_reason, input_tokens,
    output_tokens, model_version, error}. key overrides the line's own key (inline responses carry none)."""
    entry = _as_dict(entry) or {}
    out = {
        "custom_id": key if key is not None else entry.get("key"),
        "text": "",
        "finish_reason": None,
        "input_tokens": None,
        "output_tokens": None,
        "model_version": None,
        "error": None,
    }
    error = _as_dict(entry.get("error"))
    response = _as_dict(entry.get("response"))
    if error or not response:
        if isinstance(error, dict):
            detail = error.get("message") or json.dumps(error)
            code = error.get("code") or error.get("status")
            out["error"] = f"{code}: {detail}" if code else detail
        else:
            out["error"] = str(error) if error else "no response"
        return out
    out["model_version"] = _get(response, "modelVersion", "model_version")
    usage = _get(response, "usageMetadata", "usage_metadata") or {}
    out["input_tokens"] = _get(usage, "promptTokenCount", "prompt_token_count")
    answer = _get(usage, "candidatesTokenCount", "candidates_token_count")
    thoughts = _get(usage, "thoughtsTokenCount", "thoughts_token_count")
    if answer is not None or thoughts is not None:
        out["output_tokens"] = (answer or 0) + (thoughts or 0)
    candidates = response.get("candidates") or []
    if not candidates:
        feedback = _get(response, "promptFeedback", "prompt_feedback") or {}
        reason = _get(feedback, "blockReason", "block_reason")
        out["error"] = f"no candidates: {reason}" if reason else "no candidates"
        return out
    first = candidates[0]
    parts = (first.get("content") or {}).get("parts") or []
    out["text"] = "".join(p.get("text") or "" for p in parts if not p.get("thought"))
    raw = _get(first, "finishReason", "finish_reason")
    if raw is not None:
        raw = _state_name(raw)
        out["finish_reason"] = FINISH.get(raw, raw.lower())
    return out


def fetch(client, name: str) -> list[dict]:
    """Every result of an ended job: from its output file, or from inline responses if the job has those instead.

    Inline responses carry no key of mine, so they take one from their metadata if present, else from their
    position, which follows the custom_id order build_items gave them.
    """
    job = client.batches.get(name=name)
    dest = getattr(job, "dest", None)
    file_name = getattr(dest, "file_name", None)
    if file_name:
        data = client.files.download(file=file_name)
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        return [parse_result(json.loads(line)) for line in text.splitlines() if line.strip()]
    results = []
    for i, resp in enumerate(getattr(dest, "inlined_responses", None) or []):
        resp = _as_dict(resp)
        meta = resp.get("metadata") or {}
        results.append(parse_result(resp, key=meta.get("key") or custom_id(i)))
    return results
