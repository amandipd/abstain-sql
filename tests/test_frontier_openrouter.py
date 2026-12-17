"""The OpenRouter batch adapter (eval/frontier/openrouter_batch.py), with hand-written result lines and a fake client.

Nothing here touches the network or needs an API key: the fake client records each call and returns canned dicts,
and the one test of the real Client swaps urllib.request.urlopen for a stub.
"""

import io
import json
import urllib.error
import urllib.request

import pytest

from eval.frontier import __main__ as cli
from eval.frontier import common
from eval.frontier import openrouter_batch as orb
from eval.generate import DATA_ROOT

needs_data = pytest.mark.skipif(
    not (DATA_ROOT / "questions.jsonl").exists(), reason="data/instances/questions.jsonl not generated"
)

FABLE = "or-claude-fable-5.2"
OR_PRESETS = ["or-claude-fable-5.2", "or-gpt-6.3-astra", "or-gemini-4-carbon"]
ITEM = {"custom_id": "q000000", "question_id": "x", "system": "SYS", "user": "USER TEXT"}


def _success(custom_id="q000001", content="SELECT 1;", reason="stop", provider="Anthropic"):
    body = {
        "id": "gen-1",
        "object": "chat.completion",
        "model": "anthropic/claude-fable-5.2",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": reason},
        ],
        "usage": {"prompt_tokens": 560, "completion_tokens": 140, "total_tokens": 700},
    }
    if provider is not None:
        body["provider"] = provider
    return {"custom_id": custom_id, "response": {"status_code": 200, "body": body}, "error": None}


def _requests(n=3, preset_name=FABLE):
    preset = common.PRESETS[preset_name]
    return [orb.build_request(dict(ITEM, custom_id=common.custom_id(i)), preset, 1024) for i in range(n)]


class FakeClient:
    """Just enough of orb.Client for submit, poll and fetch: every call is recorded, and answers come from a list."""

    def __init__(self, answers=None):
        self.calls = []
        self._answers = list(answers or [])

    def request(self, method, path, payload=None, query=None):
        self.calls.append((method, path, payload, query))
        return self._answers.pop(0)


# ---------------------------------------------------------------- build_request and batch_payload


def test_build_request_shape():
    preset = common.PRESETS[FABLE]
    req = orb.build_request(ITEM, preset, 8192)
    assert req == {
        "custom_id": "q000000",
        "model": "anthropic/claude-fable-5.2",
        "provider": {"only": ["anthropic"], "allow_fallbacks": False},
        "body": {
            "messages": [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER TEXT"}],
            "max_tokens": 8192,
            "reasoning": {"effort": "low"},
        },
    }
    assert "provider" not in req["body"] and "model" not in req["body"]
    assert not {"temperature", "top_p"} & set(req["body"])
    assert "provider" in preset.settings  # lifting it out of the body leaves the preset alone


def test_batch_payload_key_order_survives_json():
    payload = orb.batch_payload(_requests())
    assert list(payload) == ["endpoint", "model", "provider", "completion_window", "requests"]
    assert payload["endpoint"] == "/v1/chat/completions"
    assert payload["model"] == "anthropic/claude-fable-5.2"
    assert payload["provider"] == {"only": ["anthropic"], "allow_fallbacks": False}
    assert payload["completion_window"] == "24h"
    assert [set(r) for r in payload["requests"]] == [{"custom_id", "body"}] * 3
    assert [r["custom_id"] for r in payload["requests"]] == ["q000000", "q000001", "q000002"]
    text = json.dumps(payload)
    positions = [text.index(f'"{k}"') for k in ("endpoint", "model", "provider", "completion_window", "requests")]
    assert positions == sorted(positions)
    assert list(json.loads(text)) == list(payload)


def test_batch_payload_without_provider_omits_the_key():
    preset = common.Preset(provider="openrouter", model="m/x", settings={"reasoning": {"effort": "low"}})
    reqs = [orb.build_request(dict(ITEM, custom_id=common.custom_id(i)), preset, 64) for i in range(2)]
    assert all(r["provider"] is None for r in reqs)
    payload = orb.batch_payload(reqs)
    assert list(payload) == ["endpoint", "model", "completion_window", "requests"]


def test_batch_payload_rejects_mixed_models():
    a = orb.build_request(ITEM, common.PRESETS[FABLE], 1024)
    b = orb.build_request(dict(ITEM, custom_id="q000001"), common.PRESETS["or-gpt-6.3-astra"], 1024)
    with pytest.raises(ValueError, match="one model"):
        orb.batch_payload([a, b])


def test_batch_payload_rejects_mixed_providers():
    a, b = _requests(2)
    b["provider"] = {"only": ["amazon-bedrock"], "allow_fallbacks": False}
    with pytest.raises(ValueError, match="same provider"):
        orb.batch_payload([a, b])
    b["provider"] = None
    with pytest.raises(ValueError, match="same provider"):
        orb.batch_payload([a, b])


def test_batch_payload_rejects_duplicate_custom_ids():
    a, b = _requests(2)
    b["custom_id"] = a["custom_id"]
    with pytest.raises(ValueError, match="unique"):
        orb.batch_payload([a, b])


# ---------------------------------------------------------------- submit and poll


def test_submit_posts_to_batches_and_returns_the_id():
    requests = _requests()
    client = FakeClient([{"id": "batch_or_1", "status": "validating"}])
    assert orb.submit(client, requests) == "batch_or_1"
    ((method, path, payload, query),) = client.calls
    assert (method, path, query) == ("POST", "/batches", None)
    assert payload == orb.batch_payload(requests)
    assert list(payload) == ["endpoint", "model", "provider", "completion_window", "requests"]


def test_submit_with_mixed_models_sends_nothing():
    a = orb.build_request(ITEM, common.PRESETS[FABLE], 1024)
    b = orb.build_request(dict(ITEM, custom_id="q000001"), common.PRESETS["or-gemini-4-carbon"], 1024)
    client = FakeClient()
    with pytest.raises(ValueError):
        orb.submit(client, [a, b])
    assert client.calls == []


@pytest.mark.parametrize(
    "status, state",
    [
        ("validating", "running"),
        ("in_progress", "running"),
        ("finalizing", "running"),
        ("completed", "ended"),
        ("failed", "ended"),
        ("expired", "ended"),
        ("cancelled", "ended"),
    ],
)
def test_poll_states(status, state):
    batch = {"id": "batch_or_1", "status": status, "request_counts": {"total": 5, "completed": 3, "failed": 1}}
    client = FakeClient([batch])
    assert orb.poll(client, "batch_or_1") == {
        "state": state,
        "provider_status": status,
        "counts": {"total": 5, "completed": 3, "failed": 1},
    }
    assert client.calls == [("GET", "/batches/batch_or_1", None, None)]


def test_poll_missing_counts_are_none():
    status = orb.poll(FakeClient([{"status": "validating"}]), "b")
    assert status["counts"] == {"total": None, "completed": None, "failed": None}
    assert "errors" not in status and "usage" not in status


def test_poll_error_text_and_usage_passthrough():
    usage = {"prompt_tokens": 2800, "completion_tokens": 700, "cost": 0.0252}
    batch = {
        "status": "failed",
        "request_counts": {"total": 5, "completed": 0, "failed": 5},
        "error": {"type": "insufficient_credits", "message": "balance too low"},
        "usage": usage,
    }
    status = orb.poll(FakeClient([batch]), "b")
    assert status["state"] == "ended"
    assert status["errors"] == ["insufficient_credits: balance too low"]
    assert status["usage"] == usage


def test_poll_plain_string_error():
    status = orb.poll(FakeClient([{"status": "expired", "error": "window passed"}]), "b")
    assert status["errors"] == ["window passed"]


# ---------------------------------------------------------------- parse_result


def test_parse_success():
    assert orb.parse_result(_success()) == {
        "custom_id": "q000001",
        "text": "SELECT 1;",
        "finish_reason": "stop",
        "input_tokens": 560,
        "output_tokens": 140,
        "model_version": "anthropic/claude-fable-5.2 via Anthropic",
        "error": None,
    }


def test_parse_list_of_parts_keeps_only_text():
    parts = [
        {"type": "text", "text": "SELECT "},
        {"type": "image_url", "image_url": {"url": "x"}},
        {"type": "text", "text": "1;"},
        "stray",
    ]
    assert orb.parse_result(_success(content=parts))["text"] == "SELECT 1;"


def test_parse_null_content_is_empty_text():
    r = orb.parse_result(_success(content=None))
    assert r["text"] == "" and r["error"] is None


def test_parse_truncated():
    r = orb.parse_result(_success(content="SELECT", reason="length"))
    assert r["finish_reason"] == "length"
    assert r["text"] == "SELECT"
    assert r["error"] is None


def test_parse_plain_model_when_no_provider():
    assert orb.parse_result(_success(provider=None))["model_version"] == "anthropic/claude-fable-5.2"


def test_parse_error_line_without_response():
    line = {"custom_id": "q000003", "response": None, "error": {"type": "timeout", "message": "took too long"}}
    r = orb.parse_result(line)
    assert r["custom_id"] == "q000003"
    assert r["text"] == ""
    assert r["error"] == "error: timeout: took too long"
    assert r["finish_reason"] is None and r["input_tokens"] is None


def test_parse_non_200_line():
    line = {
        "custom_id": "q000002",
        "response": {"status_code": 400, "body": {"error": {"code": 400, "message": "bad reasoning field"}}},
        "error": None,
    }
    r = orb.parse_result(line)
    assert r["text"] == ""
    assert r["error"].startswith("HTTP 400")
    assert "bad reasoning field" in r["error"]


def test_parse_error_set_alongside_200_is_still_an_error():
    line = _success()
    line["error"] = {"type": "server_error", "message": "oops"}
    r = orb.parse_result(line)
    assert r["text"] == "" and "server_error: oops" in r["error"]


def test_parse_missing_choices():
    line = _success()
    del line["response"]["body"]["choices"]
    r = orb.parse_result(line)
    assert r["text"] == "" and r["error"] == "no choices in the response"
    line["response"]["body"]["error"] = {"type": "upstream_error", "message": "provider returned nothing"}
    assert orb.parse_result(line)["error"] == "upstream_error: provider returned nothing"


def test_parse_missing_usage():
    line = _success()
    del line["response"]["body"]["usage"]
    r = orb.parse_result(line)
    assert r["input_tokens"] is None and r["output_tokens"] is None and r["text"] == "SELECT 1;"


# ---------------------------------------------------------------- fetch


def test_fetch_two_pages_passes_the_cursor_and_dedups():
    page1 = {"data": [_success("q000002", "B"), _success("q000000", "A")], "has_more": True, "next_cursor": "c1"}
    failed = {"custom_id": "q000001", "response": None, "error": {"type": "timeout", "message": "slow"}}
    page2 = {"data": [failed, _success("q000000", "A again")], "has_more": False, "next_cursor": None}
    client = FakeClient([{"id": "batch_or_1", "status": "completed"}, page1, page2])
    results = orb.fetch(client, "batch_or_1")
    assert len(results) == 3
    by_id = {r["custom_id"]: r for r in results}
    assert by_id["q000002"]["text"] == "B"
    assert by_id["q000000"]["text"] == "A again"  # one row per custom_id; the later line wins
    assert "timeout" in by_id["q000001"]["error"]
    assert client.calls == [
        ("GET", "/batches/batch_or_1", None, None),
        ("GET", "/batches/batch_or_1/results", None, {"limit": orb.PAGE, "cursor": None}),
        ("GET", "/batches/batch_or_1/results", None, {"limit": orb.PAGE, "cursor": "c1"}),
    ]


def test_fetch_stops_when_has_more_is_false_even_with_a_cursor():
    page = {"data": [_success("q000000")], "has_more": False, "next_cursor": "ignored"}
    client = FakeClient([{"status": "completed"}, page])
    assert [r["custom_id"] for r in orb.fetch(client, "b")] == ["q000000"]
    assert len(client.calls) == 2


def test_fetch_empty_batch():
    client = FakeClient([{"status": "completed"}, {"data": [], "has_more": False, "next_cursor": None}])
    assert orb.fetch(client, "b") == []


def test_fetch_takes_the_serving_company_from_the_batch_when_a_body_lacks_it():
    line = _success("q000000")
    line["response"]["body"].pop("provider", None)
    model = line["response"]["body"]["model"]
    client = FakeClient([{"status": "completed", "provider": "Anthropic"}, {"data": [line], "has_more": False}])
    assert orb.fetch(client, "b")[0]["model_version"] == f"{model} via Anthropic"


def test_fetch_waits_out_a_409_then_reads_the_page():
    class Settling(FakeClient):
        def request(self, method, path, payload=None, query=None):
            if path.endswith("/results") and not getattr(self, "raised", False):
                self.raised = True
                raise orb.HTTPStatusError("HTTP 409", 409)
            return super().request(method, path, payload, query)

    naps = []
    client = Settling([{"status": "completed"}, {"data": [_success("q000000")], "has_more": False}])
    assert [r["custom_id"] for r in orb.fetch(client, "b", sleep=naps.append)] == ["q000000"]
    assert naps == [orb.RETRY_SECONDS]


def test_fetch_does_not_retry_other_http_errors():
    class Broken(FakeClient):
        def request(self, method, path, payload=None, query=None):
            if path.endswith("/results"):
                raise orb.HTTPStatusError("HTTP 401", 401)
            return super().request(method, path, payload, query)

    with pytest.raises(orb.HTTPStatusError):
        orb.fetch(Broken([{"status": "completed"}]), "b", sleep=lambda s: None)


# ---------------------------------------------------------------- module names, the HTTP client, presets


def test_module_names():
    assert orb.PROVIDER == "openrouter" and orb.KEY_ENV == "OPENROUTER_API_KEY"
    for name in ("make_client", "build_request", "submit", "poll", "parse_result", "fetch"):
        assert callable(getattr(orb, name))
    assert cli.PROVIDERS["openrouter"] == "eval.frontier.openrouter_batch"
    client = orb.make_client("sk-or-test-not-real")  # constructing the client sends nothing
    assert isinstance(client, orb.Client) and client.api_key == "sk-or-test-not-real"


class _Resp:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_client_url_query_and_headers(monkeypatch):
    seen = []

    def fake_urlopen(req, timeout):
        seen.append((req, timeout))
        return _Resp(b'{"id": "batch_or_1"}')

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = orb.Client("sk-or-test", base_url="https://example.test/api/v1/", timeout=5)

    assert client.request("GET", "/batches/b/results", query={"limit": 500, "cursor": None}) == {"id": "batch_or_1"}
    req, timeout = seen[-1]
    assert req.full_url == "https://example.test/api/v1/batches/b/results?limit=500"
    assert req.get_method() == "GET" and req.data is None
    assert req.get_header("Authorization") == "Bearer sk-or-test"
    assert req.get_header("Content-type") is None
    assert timeout == 5

    client.request("GET", "/batches/b/results", query={"limit": 500, "cursor": "c 1"})
    assert seen[-1][0].full_url.endswith("?limit=500&cursor=c+1")

    payload = {"endpoint": "/v1/chat/completions", "model": "m", "requests": [{"custom_id": "q", "body": {}}]}
    client.request("POST", "/batches", payload)
    req = seen[-1][0]
    assert req.full_url == "https://example.test/api/v1/batches"
    assert req.get_method() == "POST"
    assert req.get_header("Content-type") == "application/json"
    assert list(json.loads(req.data.decode("utf-8"))) == ["endpoint", "model", "requests"]


def test_client_empty_body_is_an_empty_dict(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout: _Resp(b""))
    assert orb.Client("k").request("GET", "/batches/b") == {}


def test_client_http_error_becomes_runtime_error(monkeypatch):
    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 402, "Payment Required", {}, io.BytesIO(b'{"error": "low balance"}'))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="HTTP 402") as info:
        orb.Client("k").request("POST", "/batches", {"model": "m"})
    assert "low balance" in str(info.value) and "POST /batches" in str(info.value)


@pytest.mark.parametrize("name", OR_PRESETS)
def test_openrouter_presets_pin_the_lab(name):
    preset = common.PRESETS[name]
    assert preset.provider == "openrouter"
    assert preset.settings["provider"]["allow_fallbacks"] is False
    assert len(preset.settings["provider"]["only"]) == 1
    assert "/" in preset.model and not preset.model.endswith(":batch")
    req = orb.build_request(ITEM, preset, preset.max_tokens)
    assert req["provider"] == preset.settings["provider"] and "provider" not in req["body"]
    json.dumps(orb.batch_payload([req]))


def test_every_or_preset_is_listed():
    assert sorted(n for n, p in common.PRESETS.items() if p.provider == "openrouter") == sorted(OR_PRESETS)


# ---------------------------------------------------------------- the command line, as a dry run


@needs_data
def test_submit_dry_run_writes_a_preview_and_sends_nothing(tmp_path, monkeypatch, capsys):
    out = tmp_path / "runs" / "frontier"
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "OUT_DIR", out)
    for fn in (common.state_path, common.write_state, common.read_state):
        monkeypatch.setattr(fn, "__defaults__", (out,))

    def boom(*a, **k):
        raise AssertionError("a dry run must not make a client, read a key or open a connection")

    monkeypatch.setattr(orb, "make_client", boom)
    monkeypatch.setattr(orb, "submit", boom)
    monkeypatch.setattr(common, "require_key", boom)
    monkeypatch.setattr(urllib.request, "urlopen", boom)

    assert cli.main(["submit", "--model", FABLE, "--split", "dev", "--n", "5"]) == 0
    assert "Dry run: nothing sent" in capsys.readouterr().out
    name = common.run_name(common.PRESETS[FABLE].model, "dev", 5, "normal")
    preview = json.loads((out / f"{name}.preview.json").read_text(encoding="utf-8"))
    assert preview["custom_id"] == "q000000"
    assert preview["model"] == "anthropic/claude-fable-5.2"
    assert preview["provider"] == {"only": ["anthropic"], "allow_fallbacks": False}
    assert "provider" not in preview["body"]
    assert preview["body"]["max_tokens"] == common.PRESETS[FABLE].max_tokens
    assert [m["role"] for m in preview["body"]["messages"]] == ["system", "user"]
    assert not common.state_path(name).exists()


def test_poll_reads_a_just_accepted_503_as_running():
    class JustAccepted(FakeClient):
        def request(self, method, path, payload=None, query=None):
            raise orb.HTTPStatusError("HTTP 503", 503)

    status = orb.poll(JustAccepted(), "b")
    assert status["state"] == "running" and status["counts"] == {}


def test_poll_raises_other_http_errors():
    class Broken(FakeClient):
        def request(self, method, path, payload=None, query=None):
            raise orb.HTTPStatusError("HTTP 401", 401)

    with pytest.raises(orb.HTTPStatusError):
        orb.poll(Broken(), "b")
