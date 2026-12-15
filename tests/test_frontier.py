"""Tests for eval/frontier/: the shared helpers, the Anthropic batch module, and the command line, with no API calls.

Every client here is a fake built from SimpleNamespace, and every file goes to a temp folder. The tests that need
real dev questions skip when data/instances is missing.
"""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from data.generator import prompt
from eval import grade as g
from eval.frontier import __main__ as cli
from eval.frontier import anthropic_batch as ab
from eval.frontier import common
from eval.generate import DATA_ROOT, load_records, load_schema

SONNET = "claude-sonnet-5-5"
OPUS = "claude-opus-5-5"


def _need_data():
    if not (DATA_ROOT / "questions.jsonl").is_file():
        pytest.skip("data/instances is missing")


@pytest.fixture(scope="module")
def dev_records():
    _need_data()
    return load_records("dev", None, DATA_ROOT)


@pytest.fixture
def out_dir(tmp_path, monkeypatch):
    """Point every output path at tmp_path: OUT_DIR, ROOT, and the state helpers' default folder.

    state_path, write_state and read_state bind OUT_DIR as a default argument when the module loads, so patching
    common.OUT_DIR alone leaves them writing to the real runs/frontier/.
    """
    out = tmp_path / "runs" / "frontier"
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "OUT_DIR", out)
    for fn in (common.state_path, common.write_state, common.read_state):
        monkeypatch.setattr(fn, "__defaults__", (out,))
    return out


def _answer(sql: str) -> str:
    return json.dumps({"sql": sql, "abstain": False, "reason": ""})


# ---------------------------------------------------------------- common: presets, ids, prompts


def test_preset_for_known_model():
    p = common.preset_for(SONNET)
    assert p.provider == "anthropic"
    assert p.model == SONNET
    assert p.thinking_off is True


def test_preset_for_unknown_model_names_the_known_ones():
    with pytest.raises(KeyError, match="no preset for 'gpt-0'.*claude-opus-5-5"):
        common.preset_for("gpt-0")


def test_custom_id_is_zero_padded():
    assert common.custom_id(0) == "q000000"
    assert common.custom_id(42) == "q000042"
    assert common.custom_id(123456) == "q123456"


def test_system_prompt_normal_is_the_frozen_prompt():
    assert common.system_prompt("normal") == prompt.SYSTEM_PROMPT
    assert common.system_prompt() == prompt.SYSTEM_PROMPT
    assert common.system_prompt("normal", allow_abstain=False) == prompt.BASELINE_SYSTEM_PROMPT


def test_system_prompt_check_flaws_appends_the_note():
    assert common.system_prompt("check-flaws") == prompt.SYSTEM_PROMPT + common.FLAW_CHECK_NOTE


def test_system_prompt_rejects_an_unknown_variant():
    with pytest.raises(ValueError, match="variant must be one of"):
        common.system_prompt("shout")


def test_build_items_on_real_dev_records(dev_records):
    records = dev_records[:2]
    schemas: dict[str, dict] = {}
    for r in records:
        load_schema(DATA_ROOT, r["schema_id"], schemas)
    items = common.build_items(records, schemas)
    assert [it["custom_id"] for it in items] == ["q000000", "q000001"]
    assert [it["question_id"] for it in items] == [r["question_id"] for r in records]
    for it, r in zip(items, records, strict=True):
        assert it["system"] == prompt.SYSTEM_PROMPT
        assert it["user"] == prompt.build_messages(schemas[r["schema_id"]], r)[1]["content"]
    flawed = common.build_items(records, schemas, variant="check-flaws")
    assert flawed[0]["system"].endswith(common.FLAW_CHECK_NOTE)
    assert flawed[0]["user"] == items[0]["user"]


def test_estimate_cost_arithmetic():
    preset = common.Preset(provider="x", model="m", batch_usd_per_m_input=2.0, batch_usd_per_m_output=10.0)
    # 2 items of 3,500,000 characters each: 7,000,000 characters / 3.5 = 2,000,000 input tokens.
    items = [{"system": "a" * 1_500_000, "user": "b" * 2_000_000}] * 2
    cost = common.estimate_cost(items, preset, output_tokens=500_000)
    assert cost["requests"] == 2
    assert cost["input_tokens"] == 2_000_000
    assert cost["output_tokens"] == 1_000_000
    # 2M in at $2/M = $4, plus 1M out at $10/M = $10.
    assert cost["usd"] == 14.0


def test_run_name():
    assert common.run_name(OPUS, "dev200", 0, "normal") == "claude-opus-5-5__dev200__normal"
    assert common.run_name(SONNET, "dev", 3, "check-flaws") == "claude-sonnet-5-5__dev-n3__check-flaws"
    assert common.run_name("org/model:v1", "test", 0, "normal") == "org_model_v1__test__normal"


# ---------------------------------------------------------------- common: keys and state


def test_load_keys_parses_the_file(tmp_path, monkeypatch):
    path = tmp_path / ".env.frontier"
    path.write_text(
        "# a comment\n\nA_KEY=plain\nB_KEY = \"double\"\nC_KEY='single'\nnot a key line\nD_KEY=x=y\n",
        encoding="utf-8",
    )
    for k in ("A_KEY", "B_KEY", "C_KEY", "D_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert common.load_keys(path) == {"A_KEY": "plain", "B_KEY": "double", "C_KEY": "single", "D_KEY": "x=y"}


def test_load_keys_environment_wins(tmp_path, monkeypatch):
    path = tmp_path / ".env.frontier"
    path.write_text("A_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("A_KEY", "from-env")
    assert common.load_keys(path) == {"A_KEY": "from-env"}


def test_load_keys_missing_file_is_empty(tmp_path):
    assert common.load_keys(tmp_path / "nope") == {}


def test_require_key_reads_the_file_and_raises_when_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("FAKE_FRONTIER_KEY", raising=False)
    path = tmp_path / ".env.frontier"
    with pytest.raises(SystemExit, match="FAKE_FRONTIER_KEY is not set"):
        common.require_key("FAKE_FRONTIER_KEY", path)
    path.write_text("FAKE_FRONTIER_KEY=sk-test\n", encoding="utf-8")
    assert common.require_key("FAKE_FRONTIER_KEY", path) == "sk-test"


def test_state_round_trip(tmp_path):
    state = {"batch_id": "b1", "question_ids": {"q000000": "x__a001"}}
    path = common.write_state("run", state, tmp_path / "sub")
    assert path == tmp_path / "sub" / "run.batch.json"
    assert common.read_state("run", tmp_path / "sub") == state


def test_read_state_missing_exits(tmp_path):
    with pytest.raises(SystemExit, match="no batch record"):
        common.read_state("run", tmp_path)


# ---------------------------------------------------------------- common: rows


def test_to_row_success():
    result = {
        "custom_id": "q000000",
        "text": "{}",
        "finish_reason": "stop",
        "input_tokens": 600,
        "output_tokens": 40,
        "model_version": "claude-sonnet-5-5-20261101",
        "error": None,
    }
    row = common.to_row(result, "x__a001", common.preset_for(SONNET))
    assert row["question_id"] == "x__a001"
    assert row["model"] == SONNET
    assert row["completion"] == "{}"
    assert row["completion_tokens"] == 40
    assert row["input_tokens"] == 600
    assert row["finish_reason"] == "stop"
    assert row["thinking"] is False
    assert row["starts_in_thinking"] is False
    assert row["provider"] == "anthropic"
    assert row["model_version"] == "claude-sonnet-5-5-20261101"
    assert row["error"] is None
    assert row["allow_abstain"] is True
    assert row["sample"] == 0


def test_to_row_error_keeps_an_empty_completion():
    row = common.to_row({"custom_id": "q000001", "error": "expired"}, "x__a002", common.preset_for(OPUS))
    assert row["completion"] == ""
    assert row["finish_reason"] == "error"
    assert row["error"] == "expired"
    assert row["thinking"] is True  # Opus cannot turn thinking off
    assert row["starts_in_thinking"] is False


def test_to_row_output_grades(dev_records):
    record = next(r for r in dev_records if r["kind"] == "answerable")
    grader = g.Grader({record["question_id"]: record}, DATA_ROOT, purpose="eval")
    preset = common.preset_for(OPUS)  # thinking on, so starts_in_thinking=False must win in the grader
    good = common.to_row(
        {"custom_id": "q000000", "text": _answer(record["gold_sql"]), "finish_reason": "stop"},
        record["question_id"],
        preset,
    )
    bad = common.to_row({"custom_id": "q000001", "error": "no result returned"}, record["question_id"], preset)
    assert grader.grade_row(good, c=1)["outcome"] == g.CORRECT
    graded_bad = grader.grade_row(bad, c=1)
    assert graded_bad["outcome"] == g.PARSE_FAILURE
    assert graded_bad["reward"] == -1.0


# ---------------------------------------------------------------- anthropic_batch


def test_build_request():
    preset = common.preset_for(SONNET)
    item = {"custom_id": "q000007", "question_id": "x", "system": "SYS", "user": "USER"}
    req = ab.build_request(item, preset, 1024)
    assert req["custom_id"] == "q000007"
    params = req["params"]
    assert params["model"] == SONNET
    assert params["max_tokens"] == 1024
    assert params["system"] == "SYS"
    assert params["messages"] == [{"role": "user", "content": "USER"}]
    assert params["thinking"] == {"type": "between_tools"}
    assert params["output_config"] == {"effort": "low"}
    for k in ("temperature", "top_p", "top_k"):
        assert k not in params


def _succeeded(stop_reason: str, content=None):
    content = content or [NS(type="text", text="ok")]
    msg = NS(
        content=content,
        stop_reason=stop_reason,
        usage=NS(input_tokens=600, output_tokens=40),
        model="claude-opus-5-5-20261101",
    )
    return NS(custom_id="q000003", result=NS(type="succeeded", message=msg))


def test_parse_result_succeeded_joins_text_and_skips_thinking():
    content = [
        NS(type="thinking", thinking="", signature="sig"),
        NS(type="text", text='{"sql"'),
        NS(type="text", text=": 1}"),
    ]
    out = ab.parse_result(_succeeded("end_turn", content))
    assert out == {
        "custom_id": "q000003",
        "text": '{"sql": 1}',
        "finish_reason": "stop",
        "input_tokens": 600,
        "output_tokens": 40,
        "model_version": "claude-opus-5-5-20261101",
        "error": None,
    }


@pytest.mark.parametrize(
    ("stop", "finish"),
    [("end_turn", "stop"), ("stop_sequence", "stop"), ("max_tokens", "length"), ("refusal", "refusal")],
)
def test_parse_result_finish_reasons(stop, finish):
    assert ab.parse_result(_succeeded(stop))["finish_reason"] == finish


def test_parse_result_errored_and_expired():
    errored = NS(
        custom_id="q000004",
        result=NS(type="errored", error=NS(type="error", error=NS(type="invalid_request_error", message="bad field"))),
    )
    out = ab.parse_result(errored)
    assert out["error"] == "errored: bad field"
    assert out["text"] == ""
    assert out["finish_reason"] is None
    expired = ab.parse_result(NS(custom_id="q000005", result=NS(type="expired")))
    assert expired["error"] == "expired"
    assert expired["custom_id"] == "q000005"


class FakeBatches:
    def __init__(self, status="ended", entries=()):
        self.status = status
        self.entries = list(entries)
        self.created = None

    def create(self, requests):
        self.created = requests
        return NS(id="msgbatch_1")

    def retrieve(self, batch_id):
        assert batch_id == "msgbatch_1"
        counts = NS(processing=0, succeeded=2, errored=1, canceled=0, expired=0)
        return NS(processing_status=self.status, request_counts=counts)

    def results(self, batch_id):
        assert batch_id == "msgbatch_1"
        return iter(self.entries)


def test_submit_poll_fetch_with_a_fake_client():
    batches = FakeBatches(
        status="in_progress", entries=[_succeeded("end_turn"), NS(custom_id="q9", result=NS(type="canceled"))]
    )
    client = NS(messages=NS(batches=batches))
    reqs = [{"custom_id": "q000000", "params": {}}]
    assert ab.submit(client, reqs) == "msgbatch_1"
    assert batches.created == reqs
    status = ab.poll(client, "msgbatch_1")
    assert status["state"] == "running"
    assert status["provider_status"] == "in_progress"
    assert status["counts"] == {"processing": 0, "succeeded": 2, "errored": 1, "canceled": 0, "expired": 0}
    batches.status = "ended"
    assert ab.poll(client, "msgbatch_1")["state"] == "ended"
    fetched = ab.fetch(client, "msgbatch_1")
    assert [r["custom_id"] for r in fetched] == ["q000003", "q9"]
    assert fetched[1]["error"] == "canceled"


# ---------------------------------------------------------------- the command line


def test_main_presets(capsys):
    assert cli.main(["presets"]) == 0
    out = capsys.readouterr().out
    assert SONNET in out
    assert OPUS in out


SUBMIT = ["submit", "--model", SONNET, "--split", "dev", "--n", "3"]
NAME = "claude-sonnet-5-5__dev-n3__normal"


def _fake_module(batches: FakeBatches):
    return NS(
        PROVIDER="anthropic",
        KEY_ENV="ANTHROPIC_API_KEY",
        make_client=lambda key: NS(messages=NS(batches=batches)),
        build_request=ab.build_request,
        submit=ab.submit,
        poll=ab.poll,
        fetch=ab.fetch,
    )


def test_submit_dry_run_sends_nothing(out_dir, monkeypatch, capsys):
    _need_data()

    def boom(*a, **k):
        raise AssertionError("a dry run must not make a client or read a key")

    monkeypatch.setattr(ab, "make_client", boom)
    monkeypatch.setattr(common, "require_key", boom)
    assert cli.main(SUBMIT) == 0
    assert "Dry run: nothing sent" in capsys.readouterr().out
    preview = json.loads((out_dir / f"{NAME}.preview.json").read_text(encoding="utf-8"))
    assert preview["custom_id"] == "q000000"
    assert preview["params"]["model"] == SONNET
    assert not common.state_path(NAME).exists()


def _submit_for_real(monkeypatch, batches: FakeBatches) -> None:
    monkeypatch.setattr(cli, "provider_module", lambda name: _fake_module(batches))
    monkeypatch.setattr(common, "require_key", lambda env, *a: "sk-test")
    assert cli.main([*SUBMIT, "--yes"]) == 0


def test_submit_yes_writes_state_and_refuses_a_second_send(out_dir, monkeypatch):
    _need_data()
    batches = FakeBatches()
    _submit_for_real(monkeypatch, batches)
    assert len(batches.created) == 3
    state = json.loads((out_dir / f"{NAME}.batch.json").read_text(encoding="utf-8"))
    assert state["batch_id"] == "msgbatch_1"
    assert state["model"] == SONNET
    assert list(state["question_ids"]) == ["q000000", "q000001", "q000002"]
    assert len(set(state["question_ids"].values())) == 3
    with pytest.raises(SystemExit, match="already sent"):
        cli.main([*SUBMIT, "--yes"])


def test_collect_writes_a_row_for_every_question(out_dir, monkeypatch):
    _need_data()
    batches = FakeBatches()
    _submit_for_real(monkeypatch, batches)
    # Results for 2 of the 3 requests, out of order; the third never comes back.
    first, third = _succeeded("end_turn"), _succeeded("max_tokens")
    first.custom_id, third.custom_id = "q000000", "q000002"
    batches.entries = [third, first]
    assert cli.main(["collect", "--name", NAME]) == 0
    rows = [json.loads(line) for line in (out_dir / f"{NAME}.jsonl").read_text(encoding="utf-8").splitlines()]
    state = common.read_state(NAME)
    assert [r["question_id"] for r in rows] == list(state["question_ids"].values())
    assert [r["finish_reason"] for r in rows] == ["stop", "error", "length"]
    assert rows[1]["error"] == "no result returned"
    assert rows[1]["completion"] == ""
    assert rows[0]["completion"] == "ok"


def test_collect_refuses_a_running_batch(out_dir, monkeypatch):
    _need_data()
    batches = FakeBatches()
    _submit_for_real(monkeypatch, batches)
    batches.status = "in_progress"
    with pytest.raises(SystemExit, match="has not ended"):
        cli.main(["collect", "--name", NAME])
