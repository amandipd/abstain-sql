"""All 3 companies' models through OpenRouter's Batch API (POST /api/v1/batches), over plain HTTP.

Each module under eval/frontier/ offers the same names: PROVIDER, KEY_ENV, make_client, build_request, submit,
poll, fetch (and parse_result, which fetch uses and the tests call directly).

OpenRouter's batch API is not OpenAI's. Read from openrouter.ai/docs/guides/features/batch-api on 2026-12-16:
- There is no file upload. The requests go inline in the create call, each as {custom_id, body}.
- One batch holds one model and one endpoint, both set once at the top of the call. The model is the normal slug
  (anthropic/claude-fable-5.2), not a `:batch` one.
- `provider` (which company serves the batch) also sits at the top; inside a request body it pins nothing.
- OpenRouter reads the body as a stream, so endpoint, model, provider and completion_window must come before
  `requests`, or the call returns 400. Python dicts keep insertion order, and json.dumps keeps it too.
- Results are paged from GET /batches/{id}/results and arrive in any order, matched by custom_id. Each body has the
  shape of a normal chat completion. They are deleted after 30 days.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

from eval.frontier.common import Preset

PROVIDER = "openrouter"
KEY_ENV = "OPENROUTER_API_KEY"
BASE_URL = "https://openrouter.ai/api/v1"
ENDPOINT = "/v1/chat/completions"
ENDED = {"completed", "failed", "expired", "cancelled"}
PAGE = 500  # results per page: OpenRouter's default; its cap is 1,000
RETRY_CODES = {409, 503}  # the results are not readable yet: still settling, or just submitted
RETRIES, RETRY_SECONDS = 6, 10.0


class HTTPStatusError(RuntimeError):
    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


class Client:
    """The 3 HTTP calls the batch API needs, with the key in the Authorization header."""

    def __init__(self, api_key: str, base_url: str = BASE_URL, timeout: float = 120.0):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, method: str, path: str, payload: dict | None = None, query: dict | None = None) -> dict:
        url = self.base_url + path
        params = {k: v for k, v in (query or {}).items() if v is not None}
        if params:
            url += "?" + urllib.parse.urlencode(params)
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.api_key}")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:500]
            raise HTTPStatusError(f"OpenRouter {method} {path} returned HTTP {e.code}: {detail}", e.code) from None


def make_client(api_key: str) -> Client:
    return Client(api_key)


def build_request(item: dict, preset: Preset, max_tokens: int) -> dict:
    """One request, plus the model and provider that submit lifts to the top of the batch.

    The body carries the frozen system and user text, the answer cap, and the preset's settings other than
    `provider`; no sampling parameters.
    """
    settings = dict(preset.settings)
    provider = settings.pop("provider", None)
    body = {
        "messages": [{"role": "system", "content": item["system"]}, {"role": "user", "content": item["user"]}],
        "max_tokens": max_tokens,
        **settings,
    }
    return {"custom_id": item["custom_id"], "model": preset.model, "provider": provider, "body": body}


def batch_payload(requests: list[dict]) -> dict:
    """The create call's body, with every top-level field ahead of `requests` as OpenRouter requires."""
    models = {r["model"] for r in requests}
    if len(models) != 1:
        raise ValueError(f"an OpenRouter batch holds exactly one model, got {sorted(models)}")
    providers = {json.dumps(r["provider"], sort_keys=True) for r in requests}
    if len(providers) != 1:
        raise ValueError("every request in one batch must name the same provider")
    ids = [r["custom_id"] for r in requests]
    if len(set(ids)) != len(ids):
        raise ValueError("custom_id values must be unique within a batch")
    payload: dict = {"endpoint": ENDPOINT, "model": models.pop()}
    if requests[0]["provider"]:
        payload["provider"] = requests[0]["provider"]
    payload["completion_window"] = "24h"
    payload["requests"] = [{"custom_id": r["custom_id"], "body": r["body"]} for r in requests]
    return payload


def submit(client, requests: list[dict]) -> str:
    """Send the batch. OpenRouter answers 402 when the estimated cost exceeds the balance."""
    batch = client.request("POST", "/batches", batch_payload(requests))
    return batch["id"]


def poll(client, batch_id: str) -> dict:
    """{"state": "running" or "ended", "provider_status": ..., "counts": {...}}, plus the batch's error if any."""
    try:
        batch = client.request("GET", f"/batches/{batch_id}")
    except HTTPStatusError as e:
        if e.code != 503:
            raise
        # For a few seconds after a submit OpenRouter answers 503, "was just accepted and is not readable yet".
        return {"state": "running", "provider_status": "accepted, not readable yet", "counts": {}}
    counts = batch.get("request_counts") or {}
    status = {
        "state": "ended" if batch.get("status") in ENDED else "running",
        "provider_status": batch.get("status"),
        "counts": {k: counts.get(k) for k in ("total", "completed", "failed")},
    }
    if batch.get("error"):
        status["errors"] = [_error_text(batch["error"])]
    if batch.get("provider"):
        status["served_by"] = batch["provider"]
    if batch.get("usage"):
        status["usage"] = batch["usage"]  # tokens and cost in dollars, as OpenRouter bills them
    return status


def _error_text(error) -> str | None:
    if not error:
        return None
    if isinstance(error, dict):
        kind = error.get("type") or error.get("code")
        message = error.get("message")
        if kind and message:
            return f"{kind}: {message}"
        return str(message or kind or error)
    return str(error)


def _text(content) -> str:
    """A chat message's content: usually a string, sometimes a list of parts of which only text parts count."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def parse_result(line: dict) -> dict:
    """One result line as {custom_id, text, finish_reason, input_tokens, output_tokens, model_version, error}.

    output_tokens includes the reasoning tokens, which bill as output. model_version is the model the response
    names, with the company that served it after "via", so every row shows who answered.
    """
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
    choices = body.get("choices") or []
    if not choices:
        out["error"] = _error_text(body.get("error")) or "no choices in the response"
        return out
    choice = choices[0]
    out["text"] = _text((choice.get("message") or {}).get("content"))
    out["finish_reason"] = choice.get("finish_reason")
    usage = body.get("usage") or {}
    out["input_tokens"] = usage.get("prompt_tokens")
    out["output_tokens"] = usage.get("completion_tokens")
    model, served_by = body.get("model"), body.get("provider")
    out["model_version"] = f"{model} via {served_by}" if model and served_by else model
    return out


def _get_page(client, batch_id: str, cursor: str | None, sleep=time.sleep) -> dict:
    """One page of results, waiting out the 409 or 503 OpenRouter returns while results are still settling."""
    for attempt in range(RETRIES + 1):
        try:
            return client.request("GET", f"/batches/{batch_id}/results", query={"limit": PAGE, "cursor": cursor})
        except HTTPStatusError as e:
            if e.code not in RETRY_CODES or attempt == RETRIES:
                raise
            sleep(RETRY_SECONDS)
    raise AssertionError("unreachable")


def fetch(client, batch_id: str, sleep=time.sleep) -> list[dict]:
    """Every result, page by page, one per custom_id.

    A result body may not name the company that served it; the batch itself does, so those rows get it from there.
    """
    served_by = client.request("GET", f"/batches/{batch_id}").get("provider")
    results: dict[str, dict] = {}
    cursor = None
    while True:
        page = _get_page(client, batch_id, cursor, sleep)
        for line in page.get("data") or []:
            parsed = parse_result(line)
            if served_by and parsed["model_version"] and " via " not in parsed["model_version"]:
                parsed["model_version"] = f"{parsed['model_version']} via {served_by}"
            results[parsed["custom_id"]] = parsed
        cursor = page.get("next_cursor")
        if not page.get("has_more") or not cursor:
            break
    return list(results.values())
