"""The Gemini batch adapter, with hand-written result lines and a fake client: no network, no key."""

from __future__ import annotations

import importlib.util
import json
from types import SimpleNamespace

import pytest

from eval.frontier import gemini_batch as gb
from eval.frontier.common import PRESETS

PRESET = PRESETS["gemini-3.1-pro-preview"]
ITEM = {"custom_id": "q000000", "question_id": "x", "system": "SYS", "user": "USER"}

needs_sdk = pytest.mark.skipif(
    importlib.util.find_spec("google.genai") is None if importlib.util.find_spec("google") else True,
    reason="the frontier extra (google-genai) is not installed",
)


def _line(key="q000000", text="SELECT 1", finish="STOP", thought=True, camel=True):
    parts = [{"text": "thinking...", "thought": True}] if thought else []
    parts.append({"text": text})
    if camel:
        response = {
            "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish}],
            "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 20, "thoughtsTokenCount": 100},
            "modelVersion": "gemini-3.1-pro-preview-001",
        }
    else:
        response = {
            "candidates": [{"content": {"role": "model", "parts": parts}, "finish_reason": finish}],
            "usage_metadata": {"prompt_token_count": 500, "candidates_token_count": 20, "thoughts_token_count": 100},
            "model_version": "gemini-3.1-pro-preview-001",
        }
    return {"key": key, "response": response}


def test_build_request_shape():
    req = gb.build_request(ITEM, PRESET, 8192)
    assert req["key"] == "q000000"
    assert req["model"] == "gemini-3.1-pro-preview"
    body = req["request"]
    assert body["contents"] == [{"role": "user", "parts": [{"text": "USER"}]}]
    assert body["system_instruction"] == {"parts": [{"text": "SYS"}]}
    assert body["generation_config"] == {"max_output_tokens": 8192, "thinking_config": {"thinking_level": "low"}}
    assert "thinking_config" not in body
    assert "temperature" not in json.dumps(req)


def test_jsonl_strips_model():
    line = json.loads(gb.to_jsonl([gb.build_request(ITEM, PRESET, 100)]))
    assert set(line) == {"key", "request"}


def test_parse_success_skips_thoughts():
    r = gb.parse_result(_line())
    assert r == {
        "custom_id": "q000000",
        "text": "SELECT 1",
        "finish_reason": "stop",
        "input_tokens": 500,
        "output_tokens": 120,
        "model_version": "gemini-3.1-pro-preview-001",
        "error": None,
    }


def test_parse_max_tokens_and_other_reasons():
    assert gb.parse_result(_line(finish="MAX_TOKENS"))["finish_reason"] == "length"
    assert gb.parse_result(_line(finish="SAFETY"))["finish_reason"] == "safety"


def test_parse_snake_case_matches_camel_case():
    assert gb.parse_result(_line(camel=False)) == gb.parse_result(_line(camel=True))


def test_parse_joins_text_parts_without_thoughts():
    line = _line(thought=False)
    line["response"]["candidates"][0]["content"]["parts"].append({"text": " FROM t"})
    assert gb.parse_result(line)["text"] == "SELECT 1 FROM t"


def test_parse_error_line():
    r = gb.parse_result({"key": "q000007", "error": {"code": 400, "message": "bad request", "status": "INVALID"}})
    assert r["custom_id"] == "q000007"
    assert r["error"] == "400: bad request"
    assert r["text"] == "" and r["finish_reason"] is None and r["output_tokens"] is None


def test_parse_blocked_prompt_has_no_candidates():
    line = {"key": "q1", "response": {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {}}}
    assert gb.parse_result(line)["error"] == "no candidates: SAFETY"


@needs_sdk
def test_parse_sdk_object():
    from google.genai import types

    resp = types.InlinedResponse(
        response=types.GenerateContentResponse(
            model_version="m1",
            usage_metadata={"prompt_token_count": 3, "candidates_token_count": 2},
            candidates=[
                {"content": {"parts": [{"text": "hm", "thought": True}, {"text": "ok"}]}, "finish_reason": "STOP"}
            ],
        )
    )
    r = gb.parse_result(resp, key="q000003")
    assert (r["custom_id"], r["text"], r["finish_reason"], r["output_tokens"]) == ("q000003", "ok", "stop", 2)


class FakeFiles:
    def __init__(self, output: bytes = b""):
        self.output = output
        self.uploaded = None
        self.config = None

    def upload(self, *, file, config=None):
        with open(file, encoding="utf-8") as f:
            self.uploaded = f.read()
        self.config = config
        return SimpleNamespace(name="files/abc")

    def download(self, *, file):
        assert file == "files/out"
        return self.output


class FakeBatches:
    def __init__(self, job):
        self.job = job
        self.created = None

    def create(self, *, model, src, config=None):
        self.created = {"model": model, "src": src, "config": config}
        return SimpleNamespace(name="batches/123")

    def get(self, *, name):
        assert name == "batches/123"
        return self.job


def fake_client(job=None, output=b""):
    return SimpleNamespace(files=FakeFiles(output), batches=FakeBatches(job))


@needs_sdk
def test_submit_uploads_jsonl_and_creates_job():
    client = fake_client()
    items = [dict(ITEM, custom_id=f"q{i:06d}") for i in range(3)]
    name = gb.submit(client, [gb.build_request(it, PRESET, 64) for it in items])
    assert name == "batches/123"
    lines = [json.loads(x) for x in client.files.uploaded.splitlines()]
    assert [x["key"] for x in lines] == ["q000000", "q000001", "q000002"]
    assert all("model" not in x for x in lines)
    assert client.files.config.mime_type == "jsonl"
    assert client.batches.created["model"] == "gemini-3.1-pro-preview"
    assert client.batches.created["src"] == "files/abc"


def test_submit_rejects_mixed_models():
    a = gb.build_request(ITEM, PRESET, 64)
    b = dict(a, model="other")
    with pytest.raises(ValueError):
        gb.submit(fake_client(), [a, b])


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ("JOB_STATE_PENDING", "running"),
        ("JOB_STATE_RUNNING", "running"),
        ("JOB_STATE_SUCCEEDED", "ended"),
        ("JOB_STATE_FAILED", "ended"),
        ("JOB_STATE_CANCELLED", "ended"),
        ("JOB_STATE_EXPIRED", "ended"),
    ],
)
def test_poll_states(state, expected):
    status = gb.poll(fake_client(SimpleNamespace(state=state)), "batches/123")
    assert status["state"] == expected
    assert status["provider_status"] == state
    assert status["counts"] == {}


@needs_sdk
def test_poll_accepts_sdk_enum():
    from google.genai import types

    status = gb.poll(fake_client(SimpleNamespace(state=types.JobState.JOB_STATE_SUCCEEDED)), "batches/123")
    assert (status["state"], status["provider_status"]) == ("ended", "JOB_STATE_SUCCEEDED")


def test_fetch_from_file():
    lines = [_line("q000001"), {"key": "q000000", "error": {"code": 500, "message": "boom"}}]
    output = "".join(json.dumps(x) + "\n" for x in lines).encode("utf-8") + b"\n"
    job = SimpleNamespace(state="JOB_STATE_SUCCEEDED", dest=SimpleNamespace(file_name="files/out"))
    results = gb.fetch(fake_client(job, output), "batches/123")
    by_id = {r["custom_id"]: r for r in results}
    assert set(by_id) == {"q000000", "q000001"}
    assert by_id["q000001"]["text"] == "SELECT 1"
    assert by_id["q000000"]["error"] == "500: boom"


def test_fetch_inline_responses():
    inline = [
        {"response": _line()["response"]},
        {"error": {"code": 429, "message": "quota"}},
        {"response": _line()["response"], "metadata": {"key": "q000099"}},
    ]
    job = SimpleNamespace(dest=SimpleNamespace(file_name=None, inlined_responses=inline))
    results = gb.fetch(fake_client(job), "batches/123")
    assert [r["custom_id"] for r in results] == ["q000000", "q000001", "q000099"]
    assert results[1]["error"] == "429: quota"
