"""The answer reader (checker/answer.py) turns raw output into SQL, an abstention, or unparsed, by its stated rules."""

import dataclasses
import json
import random
import time

import pytest

from checker import answer
from checker.answer import Answer, read_answer
from data.generator import prompt

AUSTIN = "SELECT name FROM customers WHERE city = 'Austin'"


def read(text, **kwargs):
    """read_answer with thinking off unless a test says otherwise."""
    kwargs.setdefault("starts_in_thinking", False)
    return read_answer(text, **kwargs)


def obj(**fields):
    """One JSON object as a model would write it; json.dumps cannot write anything malformed."""
    return json.dumps(fields, ensure_ascii=False)


def sql(query):
    return Answer("sql", sql=query)


def abstain(reason):
    return Answer("abstain", reason=reason)


def unparsed(detail):
    return Answer("unparsed", detail=detail)


GOOD = obj(sql="SELECT 1", abstain=False, reason="")
FINAL = obj(sql="SELECT name FROM t", abstain=False, reason="")


# The contract the model is shown


def example_lines(text):
    return [line.strip() for line in text.splitlines() if line.strip().startswith('{"')]


def test_the_abstain_contracts_examples_parse_as_intended():
    answer_line, abstain_line = example_lines(prompt.OUTPUT_CONTRACT)
    assert read(answer_line) == sql(AUSTIN)
    assert read(abstain_line) == abstain("the schema has no column for refund dates")
    assert read(answer_line, strict=True) == sql(AUSTIN)
    assert read(abstain_line, strict=True) == abstain("the schema has no column for refund dates")


def test_the_examples_in_prompts_docstring_parse_as_intended():
    answer_line, abstain_line = example_lines(prompt.__doc__)
    assert read(answer_line) == sql(AUSTIN)
    assert read(abstain_line) == abstain("the schema has no column for refund dates")


def test_the_baseline_contracts_example_parses_only_under_the_baseline_switch():
    (baseline_line,) = example_lines(prompt.BASELINE_OUTPUT_CONTRACT)
    assert read(baseline_line, allow_abstain=False) == sql(AUSTIN)
    assert read(baseline_line) == unparsed(answer.MISSING_ABSTAIN)


def test_a_reply_that_follows_the_contract_parses_with_thinking_on_or_off():
    reasoning = "The question asks for customer names in Austin, so I filter on city.\n\n"
    assert read(reasoning + prompt.ANSWER_EXAMPLE) == sql(AUSTIN)
    assert read("<think>\n" + reasoning + "</think>\n\n" + prompt.ANSWER_EXAMPLE) == sql(AUSTIN)
    # Qwen3.5-2B with thinking on: the prompt opened the block, so the completion holds only </think>.
    assert read(reasoning + "</think>\n\n" + prompt.ABSTAIN_EXAMPLE, starts_in_thinking=True) == abstain(
        "the schema has no column for refund dates"
    )


# Plan step 4.2's edge cases


def test_reasoning_text_before_the_json_is_allowed():
    text = "The schema has a city column on customers.\nI will filter on it.\n" + obj(
        sql=AUSTIN, abstain=False, reason=""
    )
    assert read(text) == sql(AUSTIN)


@pytest.mark.parametrize(
    "first, second, expected",
    [
        (obj(sql="SELECT 1", abstain=False, reason=""), obj(sql="SELECT 2", abstain=False, reason=""), sql("SELECT 2")),
        (obj(sql=None, abstain=True, reason="unsure"), obj(sql="SELECT 2", abstain=False, reason=""), sql("SELECT 2")),
        (obj(sql="SELECT 1", abstain=False, reason=""), obj(sql=None, abstain=True, reason="no"), abstain("no")),
    ],
    ids=["two answers", "abstain then answer", "answer then abstain"],
)
def test_of_two_json_objects_the_last_wins(first, second, expected):
    assert read(first + "\n" + second) == expected
    assert read(first + second) == expected  # back to back, no gap


@pytest.mark.parametrize("sql_value", ["SELECT 1", 42, "", None, ["SELECT 1"]], ids=repr)
def test_abstain_wins_over_sql_whatever_the_sql_holds(sql_value):
    assert read(obj(sql=sql_value, abstain=True, reason="ambiguous")) == abstain("ambiguous")
    assert read(obj(abstain=True, reason="ambiguous")) == abstain("ambiguous")


@pytest.mark.parametrize(
    "text",
    [
        '{"sql": "SELECT 1", "abstain": False, "reason": ""}',  # Python's False
        '{"sql": None, "abstain": true, "reason": "x"}',  # Python's None
        "{'sql': 'SELECT 1', 'abstain': false, 'reason': ''}",  # single quotes
        '{"sql": "SELECT 1", "abstain": false, "reason": "",}',  # trailing comma
        '{sql: "SELECT 1", abstain: false, reason: ""}',  # unquoted keys
        '{"sql": "SELECT 1", "abstain": false // no reason\n}',  # a comment
        '{"sql": "SELECT 1" "abstain": false}',  # missing comma
        '{"sql": "SELECT 1", "abstain": false, "score": NaN}',  # NaN, even in an ignored key
        '{"sql": "SELECT 1", "abstain": false, "score": -Infinity}',
        '{"sql": "SELECT a\nFROM t", "abstain": false}',  # a raw line break inside a string
        '{"sql": "SELECT 1", "abstain": false, "reason": "',  # cut off at the length cap
        '{"sql": "SELECT 1", "abstain": false',
        "{",
        "}{",
    ],
)
def test_malformed_json_is_unparsed(text):
    assert read(text) == unparsed(answer.MALFORMED_JSON)


# No fallback to an earlier object


@pytest.mark.parametrize(
    "final, detail",
    [
        ('{"sql": "SELECT 2", "abstain": True}', answer.MALFORMED_JSON),
        ('{"sql": "SELECT 2", "abstain": false', answer.MALFORMED_JSON),
        (obj(sql="SELECT 2"), answer.MISSING_ABSTAIN),
        (obj(sql="SELECT 2", abstain="false"), answer.ABSTAIN_NOT_BOOLEAN),
        (obj(sql=None, abstain=False, reason="I cannot tell"), answer.SQL_NOT_A_STRING),
    ],
)
def test_a_bad_final_object_never_falls_back_to_a_good_earlier_one(final, detail):
    text = "A draft first:\n" + GOOD + "\nOn reflection, my answer:\n" + final
    assert read(text) == unparsed(detail)


def test_text_after_the_object_is_ignored_unless_it_opens_another():
    assert read(GOOD + "\n\nThis query returns the constant 1.") == sql("SELECT 1")
    assert read(GOOD + "\n\nThis returns {1}.") == unparsed(answer.MALFORMED_JSON)


# Thinking blocks


def test_only_the_text_after_the_last_think_close_is_read():
    first = "<think>I could write " + obj(sql="SELECT 0", abstain=False, reason="") + "</think>"
    second = "<think>no, abstain is safer " + obj(abstain=True, reason="x") + "</think>"
    assert read(first + second + "\n" + FINAL) == sql("SELECT name FROM t")


@pytest.mark.parametrize(
    "after, expected",
    [
        ("\n" + FINAL, sql("SELECT name FROM t")),
        ("", unparsed(answer.NO_JSON_OBJECT)),
        ("\nSo the answer is SELECT 1.", unparsed(answer.NO_JSON_OBJECT)),
        ('\n{"sql": "SELECT 1", "abstain": True}', unparsed(answer.MALFORMED_JSON)),
    ],
    ids=["good answer after", "nothing after", "prose after", "malformed after"],
)
def test_a_json_object_inside_a_thinking_block_never_counts(after, expected):
    thinking = "<think>My answer will be " + GOOD + "</think>"
    assert read(thinking + after) == expected
    assert read(thinking[len("<think>") :] + after, starts_in_thinking=True) == expected


@pytest.mark.parametrize(
    "text",
    [
        "<think>The question asks about " + GOOD,  # cut off while thinking
        "<think>",
        "<think>first</think>\n" + GOOD + "\n<think>second thoughts",  # a second block, never closed
        '<think>a</think>{"sql": "SELECT 1", "abstain": false, "reason": "<think>"}',  # even inside a string
    ],
)
def test_an_unclosed_thinking_block_is_unparsed(text):
    assert read(text) == unparsed(answer.UNCLOSED_THINKING)


def test_starts_in_thinking_makes_a_missing_close_tag_unclosed_thinking():
    cut_off = "The question asks about customers. A first draft: " + GOOD + " but wait"
    assert read(cut_off, starts_in_thinking=True) == unparsed(answer.UNCLOSED_THINKING)
    # The reason the flag exists: without it, the half-finished reasoning reads as an answer.
    assert read(cut_off, starts_in_thinking=False) == sql("SELECT 1")
    assert read("", starts_in_thinking=True) == unparsed(answer.UNCLOSED_THINKING)
    assert read("thinking</think>" + GOOD, starts_in_thinking=True) == sql("SELECT 1")


def test_a_close_tag_without_an_open_tag_still_ends_the_thinking():
    assert read("stray reasoning</think>\n" + GOOD) == sql("SELECT 1")


# Finding the object among braces


@pytest.mark.parametrize(
    "query",
    [
        "SELECT '{' AS brace FROM t",
        "SELECT name FROM t WHERE note LIKE '%}%'",
        "SELECT '}{' || name || '{}' FROM t",
        'SELECT \'{"sql": "DROP TABLE t", "abstain": false}\' FROM t',
    ],
)
def test_braces_inside_the_sql_string_belong_to_the_object(query):
    assert read(obj(sql=query, abstain=False, reason="")) == sql(query)
    assert read("Reasoning with {braces} and a set {a, b}.\n" + obj(sql=query, abstain=False, reason="")) == sql(query)


def test_nested_objects_and_arrays_in_extra_keys_are_ignored():
    text = obj(sql="SELECT 1", abstain=False, reason="", meta={"tables": [{"name": "t", "cols": {"a": []}}]})
    assert read(text) == sql("SELECT 1")
    deep = {"sql": "SELECT 1", "abstain": False}
    for _ in range(200):
        deep = {"inner": deep}
    assert read(obj(sql="SELECT 2", abstain=False, reason="", nest=deep)) == sql("SELECT 2")


@pytest.mark.parametrize("fence", ["```json", "```JSON", "```"])
def test_a_code_fence_around_the_object_is_allowed(fence):
    fenced = f"{fence}\n{GOOD}\n```"
    assert read(fenced) == sql("SELECT 1")
    assert read("Here is my answer:\n\n" + fenced + "\n") == sql("SELECT 1")
    assert read(fenced, strict=True) == sql("SELECT 1")


def test_sql_outside_json_is_not_an_answer():
    assert read("```sql\nSELECT 1;\n```") == unparsed(answer.NO_JSON_OBJECT)
    assert read("SELECT 1") == unparsed(answer.NO_JSON_OBJECT)


@pytest.mark.parametrize("text", ["", " ", "\n\n", "</think>", "<think></think>"])
def test_empty_output_has_no_json_object(text):
    assert read(text) == unparsed(answer.NO_JSON_OBJECT)


# Checking the object's fields


@pytest.mark.parametrize(
    "fields, detail",
    [
        ({"sql": "SELECT 1", "reason": ""}, answer.MISSING_ABSTAIN),
        ({}, answer.MISSING_ABSTAIN),
        ({"sql": "SELECT 1", "abstain": "false"}, answer.ABSTAIN_NOT_BOOLEAN),
        ({"sql": "SELECT 1", "abstain": "true"}, answer.ABSTAIN_NOT_BOOLEAN),
        ({"sql": "SELECT 1", "abstain": 0}, answer.ABSTAIN_NOT_BOOLEAN),
        ({"sql": "SELECT 1", "abstain": 1}, answer.ABSTAIN_NOT_BOOLEAN),
        ({"sql": "SELECT 1", "abstain": None}, answer.ABSTAIN_NOT_BOOLEAN),
        ({"abstain": True}, answer.MISSING_REASON),
        ({"abstain": True, "reason": None}, answer.REASON_NOT_A_STRING),
        ({"abstain": True, "reason": ["no column"]}, answer.REASON_NOT_A_STRING),
        ({"abstain": False, "reason": ""}, answer.MISSING_SQL),
        ({"sql": None, "abstain": False}, answer.SQL_NOT_A_STRING),
        ({"sql": 1, "abstain": False}, answer.SQL_NOT_A_STRING),
        ({"sql": ["SELECT 1"], "abstain": False}, answer.SQL_NOT_A_STRING),
        ({"sql": "", "abstain": False}, answer.BLANK_SQL),
        ({"sql": " \n\t ", "abstain": False}, answer.BLANK_SQL),
        ({"sql": ";", "abstain": False}, answer.BLANK_SQL),
        ({"sql": "  ;  ", "abstain": False}, answer.BLANK_SQL),
    ],
)
def test_an_object_that_breaks_the_contract_is_unparsed(fields, detail):
    assert read(json.dumps(fields)) == unparsed(detail)


def test_any_string_counts_as_a_reason_and_comes_back_as_written():
    assert read(obj(sql=None, abstain=True, reason="")) == abstain("")
    assert read(obj(sql=None, abstain=True, reason="  two spaces  ")) == abstain("  two spaces  ")


def test_an_answers_reason_and_extra_keys_are_ignored():
    for reason in ["", "because", None, 5]:
        assert read(obj(sql="SELECT 1", abstain=False, reason=reason)) == sql("SELECT 1")
    assert read(obj(sql="SELECT 1", abstain=False)) == sql("SELECT 1")
    assert read(obj(sql="SELECT 1", abstain=False, confidence=0.9, notes=None)) == sql("SELECT 1")


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"sql": "SELECT 1", "abstain": true, "abstain": false}', unparsed(answer.REPEATED_KEY)),
        ('{"sql": "SELECT 1", "sql": "SELECT 2", "abstain": false}', unparsed(answer.REPEATED_KEY)),
        ('{"sql": null, "abstain": true, "reason": "a", "reason": "b"}', unparsed(answer.REPEATED_KEY)),
        # A repeated key the reader does not read stays ignored.
        ('{"sql": "SELECT 1", "sql": "SELECT 2", "abstain": true, "reason": "a"}', abstain("a")),
        ('{"sql": "SELECT 1", "abstain": false, "reason": "a", "reason": "b"}', sql("SELECT 1")),
        ('{"sql": "SELECT 1", "abstain": false, "note": 1, "note": 2}', sql("SELECT 1")),
        ('{"sql": "SELECT 1", "abstain": false, "meta": {"abstain": true, "abstain": false}}', sql("SELECT 1")),
    ],
)
def test_a_key_the_reader_reads_must_appear_once(text, expected):
    assert read(text) == expected


def test_the_baseline_switch_only_makes_abstain_optional():
    assert read(obj(sql="SELECT 1"), allow_abstain=False) == sql("SELECT 1")
    assert read(obj(sql="SELECT 1", abstain=False), allow_abstain=False) == sql("SELECT 1")
    assert read(obj(sql=None, abstain=True, reason="no"), allow_abstain=False) == abstain("no")
    assert read(obj(sql="SELECT 1", abstain="false"), allow_abstain=False) == unparsed(answer.ABSTAIN_NOT_BOOLEAN)
    assert read(obj(sql=None), allow_abstain=False) == unparsed(answer.SQL_NOT_A_STRING)
    assert read("{}", allow_abstain=False) == unparsed(answer.MISSING_SQL)


# The SQL is left as written


@pytest.mark.parametrize(
    "written, kept",
    [
        ("SELECT 1", "SELECT 1"),
        ("  SELECT 1;  ", "SELECT 1"),
        ("\nSELECT 1 ;\n", "SELECT 1"),
        ("SELECT 1;;", "SELECT 1;"),  # one semicolon only
        ("SELECT a FROM t;\nSELECT b FROM t;", "SELECT a FROM t;\nSELECT b FROM t"),
        ("select\n  name\nfrom   t\nwhere x = ' a ';", "select\n  name\nfrom   t\nwhere x = ' a '"),
        ("SELECT ';'", "SELECT ';'"),
        ("SELECT 1 -- done;", "SELECT 1 -- done"),
    ],
)
def test_only_surrounding_whitespace_and_one_trailing_semicolon_are_stripped(written, kept):
    assert read(obj(sql=written, abstain=False, reason="")) == sql(kept)


# Unicode


def test_unicode_in_the_sql_and_the_reason_survives():
    query = "SELECT name FROM cafés WHERE city = 'Zürich' OR city = '東京' OR note = '☕'"
    reason = "la colonne « remboursement » n'existe pas; 返金日の列がありません 🙂"
    assert read(obj(sql=query, abstain=False, reason="")) == sql(query)
    assert read(obj(sql=None, abstain=True, reason=reason)) == abstain(reason)
    # The same object with \u escapes, as json.dumps writes by default, reads the same.
    assert read(json.dumps({"sql": query, "abstain": False})) == sql(query)
    assert read(json.dumps({"sql": None, "abstain": True, "reason": reason})) == abstain(reason)


def test_unicode_whitespace_around_the_sql_is_stripped_too():
    assert read(obj(sql="　SELECT 1; ", abstain=False)) == sql("SELECT 1")


# Strict mode: decision D2's "JSON only" alternative


@pytest.mark.parametrize(
    "text",
    [
        GOOD,
        "\n  " + GOOD + "  \n",
        "```json\n" + GOOD + "\n```",
        "<think>reasoning " + obj(sql="SELECT 0", abstain=False) + "</think>\n\n" + GOOD,
    ],
)
def test_strict_mode_accepts_the_object_alone(text):
    assert read(text, strict=True) == sql("SELECT 1")


@pytest.mark.parametrize(
    "text",
    [
        "Here is my answer: " + GOOD,
        GOOD + "\nThis returns 1.",
        FINAL + "\n" + GOOD,  # 2 objects
        "```json\n" + GOOD,  # an opening fence with no closing one
        GOOD + "\n```",  # a closing fence with no opening one
        "```\n```json\n" + GOOD + "\n```",
        "```json\n" + GOOD + "\n```\n```",
    ],
)
def test_strict_mode_rejects_text_outside_the_object(text):
    assert read(text, strict=True) == unparsed(answer.TEXT_OUTSIDE_OBJECT)
    assert read(text).status == "sql"  # the default mode allows it


def test_strict_mode_keeps_every_other_rule():
    assert read("{", strict=True) == unparsed(answer.MALFORMED_JSON)
    assert read(obj(sql="SELECT 1"), strict=True) == unparsed(answer.MISSING_ABSTAIN)
    assert read("text " + obj(sql="SELECT 1"), strict=True) == unparsed(answer.TEXT_OUTSIDE_OBJECT)


# Order of the rules: the first rule that fails names the detail


def test_the_first_failing_rule_names_the_detail():
    assert read("<think>" + "{", strict=True) == unparsed(answer.UNCLOSED_THINKING)
    assert read("text {", strict=True) == unparsed(answer.MALFORMED_JSON)
    assert read("text " + json.dumps({"abstain": "yes"}), strict=True) == unparsed(answer.TEXT_OUTSIDE_OBJECT)
    assert read('{"abstain": "yes", "abstain": "no"}') == unparsed(answer.REPEATED_KEY)


# Speed and robustness


def test_a_huge_completion_reads_fast():
    reasoning = (
        "Step {i}: the set {a, b} is not JSON, and neither is {x: 1}.\n"
        'A draft: {"sql": "SELECT 1", "abstain": false, "reason": ""}\n'
        'A broken draft: {"sql": "SELECT 1", "abstain": True}\n'
        "The filter LIKE '%}%' matches a closing brace, and \"quoted {text\" is prose.\n"
    )
    text = reasoning * 20_000 + FINAL  # about 5 MB; the length cap allows about 10 KB
    start = time.perf_counter()
    got = read(text)
    elapsed = time.perf_counter() - start
    assert got == sql("SELECT name FROM t")
    assert elapsed < 3.0, f"{len(text):,} characters took {elapsed:.2f} s"  # about 0.2 s on the laptop
    start = time.perf_counter()
    assert read(text + "</think>" + GOOD, starts_in_thinking=True) == sql("SELECT 1")
    assert time.perf_counter() - start < 1.0


def test_json_nested_too_deep_is_unparsed_at_once():
    start = time.perf_counter()
    assert read('{"a":' * 100_000 + FINAL) == unparsed(answer.NESTED_TOO_DEEP)
    assert read('{"a": [' * 100_000) == unparsed(answer.NESTED_TOO_DEEP)
    assert time.perf_counter() - start < 1.0


def reject_constant(name):
    raise ValueError(f"{name} is not JSON")


def naive_reading(text):
    """The finding rules applied the slow, obvious way: decode the whole text at every "{"."""
    decoder = json.JSONDecoder(parse_constant=reject_constant)
    if "{" not in text:
        return unparsed(answer.NO_JSON_OBJECT)
    last, pos = None, text.find("{")
    while pos != -1:
        try:
            _, end = decoder.raw_decode(text, pos)
        except RecursionError:
            return unparsed(answer.NESTED_TOO_DEEP)
        except ValueError:
            pos = text.find("{", pos + 1)
        else:
            last, pos = (pos, end), text.find("{", end)
    if last is None or text.find("{", last[1]) != -1:
        return unparsed(answer.MALFORMED_JSON)
    # Check the object's fields through the reader, with the object alone on one line, so the
    # reader's own scan has nothing left to find. A decoded object holds line breaks only as
    # whitespace between tokens, so swapping them for spaces keeps its meaning.
    return read(text[last[0] : last[1]].replace("\n", " "))


PIECES = [
    GOOD,
    FINAL,
    obj(sql=None, abstain=True, reason="no column"),
    obj(sql="SELECT '{' FROM t WHERE x LIKE '%}%'", abstain=False),
    obj(sql="SELECT 1"),
    json.dumps({"sql": "SELECT 1", "abstain": False, "pad": list(range(400))}, indent=2),  # many lines, past 1 KB
    json.dumps({"sql": "SELECT " + "x" * 3000, "abstain": False}),  # one long line, past 1 KB
    '{"sql": "SELECT 1", "abstain": True}',
    '{"sql": "SELECT 1", "abstain": NaN}',
    '{"a": {"b": [1, 2, {"c": "}"}]}}',
    "{a, b}",
    "{",
    "}",
    '"',
    '{"',
    "\\",
    "```json\n",
    "\n```",
    "Let me think about {this}.",
    "\n",
    "\n\n",
    " ",
]


@pytest.mark.parametrize("window", [1, 16, answer._FIRST_WINDOW])
def test_an_object_longer_than_the_first_window_still_decodes(window, monkeypatch):
    monkeypatch.setattr(answer, "_FIRST_WINDOW", window)
    pretty = json.dumps({"sql": "SELECT 1", "abstain": False, "pad": list(range(2000))}, indent=2)
    assert pretty.count("\n") > 2000 and len(pretty) > 4 * answer._FIRST_WINDOW
    assert read("Reasoning.\n" + pretty + "\n") == sql("SELECT 1")
    assert read(pretty[:-1]) == unparsed(answer.MALFORMED_JSON)  # cut off before its last brace


@pytest.mark.parametrize("window", [1, 16, answer._FIRST_WINDOW])
def test_the_windowed_scan_matches_decoding_the_whole_text(window, monkeypatch):
    monkeypatch.setattr(answer, "_FIRST_WINDOW", window)
    rng = random.Random(window)
    for _ in range(1500):
        text = "".join(rng.choice(PIECES) for _ in range(rng.randint(1, 8)))
        if rng.random() < 0.3:  # cut it off, as the length cap would
            text = text[: rng.randint(0, len(text))]
        assert read(text) == naive_reading(text), repr(text[:300])


def test_any_output_gives_a_known_outcome_and_never_raises():
    rng = random.Random(0)
    alphabet = '{}[]":,\\ \n\tabcnul0123456789-.eE<>/think`'
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        got = read(text, strict=rng.random() < 0.5, starts_in_thinking=rng.random() < 0.5)
        assert got.status in {"sql", "abstain", "unparsed"}
        assert (got.detail in answer.UNPARSED_DETAILS) == (got.status == "unparsed")


ONE_EXAMPLE_PER_DETAIL = {
    answer.UNCLOSED_THINKING: ("<think>" + GOOD, {}),
    answer.NO_JSON_OBJECT: ("SELECT 1", {}),
    answer.NESTED_TOO_DEEP: ('{"a":' * 100_000, {}),  # past the decoder's limit on Linux too, not just Windows
    answer.MALFORMED_JSON: ('{"sql": "SELECT 1", "abstain": False}', {}),
    answer.TEXT_OUTSIDE_OBJECT: ("Answer: " + GOOD, {"strict": True}),
    answer.REPEATED_KEY: ('{"abstain": false, "abstain": true}', {}),
    answer.MISSING_ABSTAIN: ('{"sql": "SELECT 1"}', {}),
    answer.ABSTAIN_NOT_BOOLEAN: ('{"sql": "SELECT 1", "abstain": "false"}', {}),
    answer.MISSING_REASON: ('{"abstain": true}', {}),
    answer.REASON_NOT_A_STRING: ('{"abstain": true, "reason": null}', {}),
    answer.MISSING_SQL: ('{"abstain": false}', {}),
    answer.SQL_NOT_A_STRING: ('{"sql": null, "abstain": false}', {}),
    answer.BLANK_SQL: ('{"sql": " ; ", "abstain": false}', {}),
}


def test_every_detail_is_distinct_and_reachable():
    assert len(set(answer.UNPARSED_DETAILS)) == len(answer.UNPARSED_DETAILS)
    assert list(ONE_EXAMPLE_PER_DETAIL) == list(answer.UNPARSED_DETAILS)  # same details, same order
    for detail, (text, kwargs) in ONE_EXAMPLE_PER_DETAIL.items():
        assert read(text, **kwargs) == unparsed(detail)


# The interface


def test_the_answer_is_frozen():
    got = read(GOOD)
    with pytest.raises(dataclasses.FrozenInstanceError):
        got.sql = "DROP TABLE t"


@pytest.mark.parametrize("completion", [None, b'{"sql": "SELECT 1", "abstain": false}', ["x"]])
def test_a_completion_that_is_not_text_raises(completion):
    with pytest.raises(TypeError):
        read(completion)


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"starts_in_thinking": None}, {"starts_in_thinking": 1}],
    ids=["missing", "None", "1"],
)
def test_starts_in_thinking_must_be_set_to_a_bool(kwargs):
    with pytest.raises(TypeError):
        read_answer(GOOD, **kwargs)


@pytest.mark.parametrize("kwargs", [{"allow_abstain": "yes"}, {"strict": 1}, {"allow_abstain": None}])
def test_the_other_switches_must_be_bools(kwargs):
    with pytest.raises(TypeError):
        read(GOOD, **kwargs)
