"""The OpenAI batch adapter (eval/frontier/openai_batch.py), with hand-written result lines and a fake client.

Nothing here touches the network or needs an API key: the fake client records each call and returns fixed objects.
"""

import importlib.util
import json
from types import SimpleNamespace

import pytest

from eval.frontier import common
from eval.frontier import openai_batch as ob

ITEM = {"custom_id": "q000000", "question_id": "x", "system": "SYS", "user": "USER TEXT"}


def _success(custom_id="q000001", parts=("SELECT 1;",), status="completed", reason=None):
    content = [{"type": "output_text", "text": p, "annotations": []} for p in parts]
    return {
        "id": "batch_req_1",
        "custom_id": custom_id,
        "response": {
            "status_code": 200,
            "request_id": "req_1",
            "body": {
                "id": "resp_1",
                "object": "response",
                "model": "gpt-6.2-sol-2026-11-01",
                "status": status,
                "incomplete_details": {"reason": reason} if reason else None,
                "output": [
                    {"type": "reasoning", "id": "rs_1", "summary": []},
                    {"type": "message", "id": "msg_1", "role": "assistant", "content": content},
                ],
                "usage": {
                    "input_tokens": 560,
                    "output_tokens": 140,
                    "output_tokens_details": {"reasoning_tokens": 100},
                    "total_tokens": 700,
                },
            },
        },
        "error": None,
    }


def test_build_request_shape():
    preset = common.PRESETS["gpt-6.2-sol"]
    req = ob.build_request(ITEM, preset, 8192)
    assert req["custom_id"] == "q000000"
    assert req["method"] == "POST"
    assert req["url"] == "/v1/responses"
    body = req["body"]
    assert body == {
        "model": "gpt-6.2-sol",
        "instructions": "SYS",
        "input": "USER TEXT",
        "max_output_tokens": 8192,
        "reasoning": {"effort": "low"},
    }
    assert "temperature" not in body


@pytest.mark.parametrize("name", ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra"])
def test_every_openai_preset_builds_without_sampling_params(name):
    preset = common.PRESETS[name]
    body = ob.build_request(ITEM, preset, preset.max_tokens)["body"]
    assert body["model"] == name
    assert body["reasoning"] == preset.settings["reasoning"]
    assert not {"temperature", "top_p"} & set(body)
    json.dumps(body)  # a JSONL line must serialize


def test_parse_success():
    r = ob.parse_result(_success())
    assert r == {
        "custom_id": "q000001",
        "text": "SELECT 1;",
        "finish_reason": "stop",
        "input_tokens": 560,
        "output_tokens": 140,
        "model_version": "gpt-6.2-sol-2026-11-01",
        "error": None,
    }


def test_parse_joins_output_text_parts_and_skips_other_types():
    line = _success(parts=("SELECT ", "1;"))
    content = line["response"]["body"]["output"][1]["content"]
    content.insert(1, {"type": "refusal", "refusal": "no"})
    assert ob.parse_result(line)["text"] == "SELECT 1;"


def test_parse_truncated():
    r = ob.parse_result(_success(parts=("SELECT",), status="incomplete", reason="max_output_tokens"))
    assert r["finish_reason"] == "length"
    assert r["text"] == "SELECT"
    assert r["error"] is None


def test_parse_other_incomplete_reason_kept():
    r = ob.parse_result(_success(parts=(), status="incomplete", reason="content_filter"))
    assert r["finish_reason"] == "content_filter"
    assert r["text"] == ""


def test_parse_missing_usage_and_model():
    line = _success()
    del line["response"]["body"]["usage"]
    del line["response"]["body"]["model"]
    r = ob.parse_result(line)
    assert r["input_tokens"] is None and r["output_tokens"] is None and r["model_version"] is None
    assert r["text"] == "SELECT 1;"


def test_parse_non_200_line():
    line = {
        "id": "batch_req_2",
        "custom_id": "q000002",
        "response": {
            "status_code": 400,
            "request_id": "req_2",
            "body": {"error": {"message": "Unsupported parameter: 'temperature'", "type": "invalid_request_error"}},
        },
        "error": None,
    }
    r = ob.parse_result(line)
    assert r["custom_id"] == "q000002"
    assert r["text"] == ""
    assert r["error"].startswith("HTTP 400")
    assert "temperature" in r["error"]
    assert r["finish_reason"] is None


def test_parse_error_file_line_without_response():
    line = {
        "id": "batch_req_3",
        "custom_id": "q000003",
        "response": None,
        "error": {"code": "batch_expired", "message": "This request could not be executed before the window."},
    }
    r = ob.parse_result(line)
    assert r["text"] == ""
    assert r["error"].startswith("error: batch_expired")


def test_parse_error_set_alongside_200_is_still_an_error():
    line = _success()
    line["error"] = {"code": "server_error", "message": "oops"}
    r = ob.parse_result(line)
    assert r["text"] == "" and "server_error" in r["error"]


class FakeClient:
    """Just enough of openai.OpenAI for submit, poll and fetch; every call is recorded."""

    def __init__(self, batch=None, files=None):
        self.calls = []
        self._batch = batch
        self._files = files or {}
        self.files = SimpleNamespace(create=self._file_create, content=self._file_content)
        self.batches = SimpleNamespace(create=self._batch_create, retrieve=self._batch_retrieve)

    def _file_create(self, *, file, purpose):
        self.calls.append(("files.create", file, purpose))
        return SimpleNamespace(id="file-in")

    def _file_content(self, file_id):
        self.calls.append(("files.content", file_id))
        return SimpleNamespace(text=self._files[file_id])

    def _batch_create(self, *, input_file_id, endpoint, completion_window):
        self.calls.append(("batches.create", input_file_id, endpoint, completion_window))
        return SimpleNamespace(id="batch_1")

    def _batch_retrieve(self, batch_id):
        self.calls.append(("batches.retrieve", batch_id))
        return self._batch


def test_submit_uploads_jsonl_then_creates_batch():
    preset = common.PRESETS["gpt-6.1-terra"]
    items = [dict(ITEM, custom_id=common.custom_id(i)) for i in range(3)]
    requests = [ob.build_request(it, preset, 1024) for it in items]
    client = FakeClient()
    assert ob.submit(client, requests) == "batch_1"
    (name, file, purpose), create = client.calls
    assert name == "files.create" and purpose == "batch"
    filename, data = file
    assert filename.endswith(".jsonl")
    lines = [json.loads(x) for x in data.decode("utf-8").splitlines()]
    assert lines == requests
    assert create == ("batches.create", "file-in", "/v1/responses", "24h")


def test_submit_rejects_mixed_models():
    a = ob.build_request(ITEM, common.PRESETS["gpt-6.1-terra"], 1024)
    b = ob.build_request(dict(ITEM, custom_id="q000001"), common.PRESETS["gpt-6.2-sol"], 1024)
    with pytest.raises(ValueError, match="one model"):
        ob.submit(FakeClient(), [a, b])


@pytest.mark.parametrize(
    "status, state",
    [
        ("validating", "running"),
        ("in_progress", "running"),
        ("finalizing", "running"),
        ("cancelling", "running"),
        ("completed", "ended"),
        ("failed", "ended"),
        ("expired", "ended"),
        ("cancelled", "ended"),
    ],
)
def test_poll_states(status, state):
    batch = SimpleNamespace(status=status, request_counts=SimpleNamespace(total=5, completed=3, failed=1))
    client = FakeClient(batch=batch)
    assert ob.poll(client, "batch_1") == {
        "state": state,
        "provider_status": status,
        "counts": {"total": 5, "completed": 3, "failed": 1},
    }
    assert client.calls == [("batches.retrieve", "batch_1")]


def test_fetch_reads_output_and_error_files_keyed_by_custom_id():
    out_lines = [_success("q000002", ("B",)), _success("q000000", ("A",))]  # out of order on purpose
    err_line = {
        "id": "batch_req_9",
        "custom_id": "q000001",
        "response": {"status_code": 500, "request_id": "r", "body": {"error": {"message": "boom"}}},
        "error": None,
    }
    files = {
        "file-out": "".join(json.dumps(x) + "\n" for x in out_lines),
        "file-err": json.dumps(err_line) + "\n\n",
    }
    batch = SimpleNamespace(output_file_id="file-out", error_file_id="file-err")
    client = FakeClient(batch=batch, files=files)
    results = {r["custom_id"]: r for r in ob.fetch(client, "batch_1")}
    assert set(results) == {"q000000", "q000001", "q000002"}
    assert results["q000000"]["text"] == "A"
    assert results["q000002"]["text"] == "B"
    assert results["q000001"]["text"] == "" and "boom" in results["q000001"]["error"]
    assert ("files.content", "file-out") in client.calls and ("files.content", "file-err") in client.calls


def test_fetch_without_error_file():
    batch = SimpleNamespace(output_file_id="file-out", error_file_id=None)
    client = FakeClient(batch=batch, files={"file-out": json.dumps(_success("q000000")) + "\n"})
    results = ob.fetch(client, "batch_1")
    assert [r["custom_id"] for r in results] == ["q000000"]
    assert all(c[0] != "files.content" or c[1] == "file-out" for c in client.calls)


def test_results_become_rows():
    preset = common.PRESETS["gpt-6.3-astra"]
    row = common.to_row(ob.parse_result(_success()), "question-1", preset)
    assert row["provider"] == "openai" and row["completion"] == "SELECT 1;" and row["thinking"] is True


@pytest.mark.skipif(importlib.util.find_spec("openai") is None, reason="the frontier extra is not installed")
def test_make_client_is_lazy_and_module_names_exist():
    assert ob.PROVIDER == "openai" and ob.KEY_ENV == "OPENAI_API_KEY"
    for name in ("make_client", "build_request", "submit", "poll", "parse_result", "fetch"):
        assert callable(getattr(ob, name))
    client = ob.make_client("sk-test-not-real")  # constructing the client sends nothing
    assert hasattr(client, "batches") and hasattr(client, "files")
