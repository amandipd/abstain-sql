"""Read a model's raw output as SQL to run, an abstention, or unparsed (plan steps 4.1 and 4.2).

The reward and every evaluation score what the model said, so all of them read
it through this one function. read_answer() turns a completion into 1 of 3
outcomes: SQL to run, an abstention with its reason, or unparsed, which the
reward scores as -c, the same as a wrong answer. Unparsed output has to cost
something; if it scored 0, the model could decline without saying so, and the
abstain field would stop being the only safe exit. An unparsed result names its
cause in a short fixed `detail`, one of UNPARSED_DETAILS, so failures can be
counted by cause.

The output contract in data/generator/prompt.py asks the model to end its reply
with one JSON object:

    {"sql": "SELECT name FROM customers WHERE city = 'Austin'", "abstain": false, "reason": ""}
    {"sql": null, "abstain": true, "reason": "the schema has no column for refund dates"}

Rules
-----
The rules run in the order written here, and the first one that fails names
the detail, quoted after its rule.

Thinking blocks. Qwen3.5-2B and SmolLM3-3B write their reasoning between
<think> and </think>. Both tags reach this reader, since neither tokenizer marks
them as special tokens, the kind that decoding drops.

- I read only the answer text: everything after the last </think>, or the
  whole completion if it has none. Reasoning inside a thinking block never
  counts, even when it holds a well-formed JSON object.
- A <think> anywhere in the answer text, even inside a JSON string, means the
  completion ended inside a thinking block, almost always because it hit the
  length cap (the most tokens a completion may hold): "unclosed thinking".
- With thinking on, Qwen3.5-2B's chat template opens the block itself. The
  prompt ends with <think>, so the completion starts inside the block and holds
  only </think>. The caller says so with starts_in_thinking=True, and then a
  completion with no </think> is "unclosed thinking" too. Pass False when
  thinking is off, and for SmolLM3-3B, which writes its own <think>. The flag
  has no default on purpose: guessed wrong, it would read a cut-off completion
  as if its half-finished reasoning were the answer.
- Gemma 4 E2B, the possible control model, turns thinking on with its own
  <|think|> token rather than these tags (results/models.md). How it marks
  reasoning in its output is unchecked, so its output may need one more rule.

Finding the object.

- I read the answer text left to right. At each "{", Python's JSON decoder
  (json.JSONDecoder.raw_decode, which decodes one value starting at a given
  position and reports where it ends) tries to decode an object. If it
  succeeds, I record the object and resume after its end; if not, I move on to
  the next "{". A brace inside a JSON string, such as '{' or LIKE '%}%' in the
  SQL, belongs to the object that holds it, and so does a nested object;
  neither starts a new one.
- The last object recorded is the answer. Reasoning text and drafted objects
  before it are allowed (decision D2's default), and so is a markdown code
  fence (the ``` lines that wrap a block of code) around it.
- No "{" in the answer text: "no JSON object".
- JSON nested deeper than the decoder can follow: "JSON nested too deep". The
  scan stops there, since I cannot tell where that object ends. The limit
  depends on the machine: about 3,000 levels on the Windows laptop, more on
  Linux. A completion within the length cap (at most 2,048 tokens) cannot
  nest that deep, so the difference never reaches training.
- The answer object must contain the last "{" of the answer text. If it does
  not, the model's final attempt at an object failed to decode: "malformed
  JSON". This holds even when an earlier object decoded. I never fall back to
  that earlier object, or a model could hide a broken final answer behind a
  good draft. Text after the object is ignored as long as it holds no "{",
  though the contract asks for none.
- JSON means strict JSON. Python's True and None, single quotes, trailing
  commas, comments, raw line breaks inside strings, NaN, and Infinity all fail
  to decode. I never repair output; repair would let the model be sloppy for
  free.
- strict=True gives decision D2's alternative, JSON only. The answer text must
  then be the object alone, apart from whitespace and one code fence wrapped
  around it: "text outside the JSON object". A thinking block before the
  answer text is still allowed.

Checking the object. I read at most 3 keys, "abstain", "sql", and "reason", and
ignore every other key.

- A key I read must appear once: "repeated key". JSON leaves a repeated key's
  meaning undefined, and Python would silently keep the last copy. A repeated
  key I do not read, such as "sql" in an abstention, stays ignored.
- "abstain" must be present: "missing abstain". The one exception is the
  accuracy-only baseline, whose contract shows no abstain key. With
  allow_abstain=False, the same switch build_messages() takes, a missing
  "abstain" reads as false; every other rule stays the same.
- "abstain" must be a JSON boolean, true or false: "abstain not a boolean".
  The string "false", 0, 1, and null all fail.
- "abstain": true wins. The result is an abstention, and "sql" is ignored
  whatever it holds. "reason" must be a string ("missing reason", "reason not
  a string"); any string counts, the empty one included, and I return it as
  written.
- "abstain": false means an answer, and "reason" is ignored. "sql" must be a
  string ("missing sql", "sql not a string"). "sql": null counts as "sql not a
  string", never as an abstention.

The SQL.

- I strip surrounding whitespace and one trailing semicolon, then any
  whitespace the semicolon exposed, and change nothing else. SQL that is blank
  after that: "blank sql".
- I check the answer's shape, never its SQL. Whether the SQL is one read-only
  query is checker/execute.py's call.

Cost. Only a "{" followed by a quote or a closing brace can start an object, so
only those cost a decode attempt. Each attempt decodes a window that ends at a
line break; no JSON string, number, or literal can cross one, so the window
gives the same result as the whole text, and tests/test_answer.py checks that
against the slow way. On text with line breaks the scan is linear: 5 MB of
reasoning full of braces and drafted objects, whole and broken, reads in about
0.1 seconds on the laptop. Text with no line breaks, and broken JSON nested
hundreds of levels deep, cost more, about the square of their length or depth;
within the length cap, about 10 KB, even those read in a few hundredths of a
second.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

# Every cause of an unparsed result, in the order the reader checks them.
UNCLOSED_THINKING = "unclosed thinking"
NO_JSON_OBJECT = "no JSON object"
NESTED_TOO_DEEP = "JSON nested too deep"
MALFORMED_JSON = "malformed JSON"
TEXT_OUTSIDE_OBJECT = "text outside the JSON object"
REPEATED_KEY = "repeated key"
MISSING_ABSTAIN = "missing abstain"
ABSTAIN_NOT_BOOLEAN = "abstain not a boolean"
MISSING_REASON = "missing reason"
REASON_NOT_A_STRING = "reason not a string"
MISSING_SQL = "missing sql"
SQL_NOT_A_STRING = "sql not a string"
BLANK_SQL = "blank sql"
UNPARSED_DETAILS = (
    UNCLOSED_THINKING,
    NO_JSON_OBJECT,
    NESTED_TOO_DEEP,
    MALFORMED_JSON,
    TEXT_OUTSIDE_OBJECT,
    REPEATED_KEY,
    MISSING_ABSTAIN,
    ABSTAIN_NOT_BOOLEAN,
    MISSING_REASON,
    REASON_NOT_A_STRING,
    MISSING_SQL,
    SQL_NOT_A_STRING,
    BLANK_SQL,
)

# A "{" can start an object only if JSON whitespace and then a quote or "}" follow it;
# every other "{" would fail at once, so the reader skips it without a decode attempt.
_OBJECT_START = re.compile(r'\{[ \t\n\r]*["}]')
_FIRST_WINDOW = 1024  # characters past the "{" before a decode window may end

# Strict mode: what may sit before and after the object. Group 1 is the code fence, if any.
_BEFORE_OBJECT = re.compile(r"\s*(```[^\s`]*\s*)?")
_AFTER_OBJECT = re.compile(r"\s*(```\s*)?")


@dataclass(frozen=True)
class Answer:
    """What the model said. Each field outside its own status is None."""

    status: Literal["sql", "abstain", "unparsed"]
    sql: str | None = None  # status "sql": the query, minus surrounding whitespace and one trailing semicolon
    reason: str | None = None  # status "abstain": the model's reason as written, possibly empty
    detail: str | None = None  # status "unparsed": the cause, one of UNPARSED_DETAILS


class _Unparsed(Exception):
    """Stops the reader at the first rule that fails."""

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class _Object(dict):
    """A decoded JSON object that remembers which keys it held more than once."""

    repeated: frozenset[str] = frozenset()


def _object_from_pairs(pairs: list[tuple[str, object]]) -> _Object:
    obj = _Object(pairs)
    if len(obj) < len(pairs):
        seen: set[str] = set()
        repeated: set[str] = set()
        for key, _ in pairs:
            (repeated if key in seen else seen).add(key)
        obj.repeated = frozenset(repeated)
    return obj


def _reject_constant(name: str):
    raise ValueError(f"{name} is not JSON")


_DECODER = json.JSONDecoder(object_pairs_hook=_object_from_pairs, parse_constant=_reject_constant)


def read_answer(
    completion: str, *, starts_in_thinking: bool, allow_abstain: bool = True, strict: bool = False
) -> Answer:
    """Read one completion as SQL, an abstention, or unparsed, by the rules in this module's docstring.

    starts_in_thinking: True when the prompt itself opened a thinking block, as
    Qwen3.5-2B's chat template does with thinking on. allow_abstain=False reads
    the accuracy-only baseline's contract. strict=True allows nothing but the
    JSON object after any thinking block. Never raises on model output; raises
    TypeError only when the caller passes the wrong types.
    """
    if not isinstance(completion, str):
        raise TypeError(f"completion must be a str, got {type(completion).__name__}")
    for name, flag in (
        ("starts_in_thinking", starts_in_thinking),
        ("allow_abstain", allow_abstain),
        ("strict", strict),
    ):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} must be True or False, got {flag!r}")
    try:
        text = _answer_text(completion, starts_in_thinking)
        obj, start, end = _last_object(text)
        if strict:
            _check_alone(text, start, end)
        return _check_fields(obj, allow_abstain)
    except _Unparsed as e:
        return Answer("unparsed", detail=e.detail)


def _answer_text(completion: str, starts_in_thinking: bool) -> str:
    """The text after the last </think>, or the whole completion if there is none."""
    close = completion.rfind(THINK_CLOSE)
    if close != -1:
        text = completion[close + len(THINK_CLOSE) :]
    elif starts_in_thinking:
        raise _Unparsed(UNCLOSED_THINKING)
    else:
        text = completion
    if THINK_OPEN in text:
        raise _Unparsed(UNCLOSED_THINKING)
    return text


def _last_object(text: str) -> tuple[_Object, int, int]:
    """The last object in reading order, with its start and end, if it holds the text's last "{"."""
    if "{" not in text:
        raise _Unparsed(NO_JSON_OBJECT)
    last = None
    start = _OBJECT_START.search(text)
    while start:
        found = _decode_at(text, start.start())
        if found is None:
            start = _OBJECT_START.search(text, start.start() + 1)
        else:
            last = found
            start = _OBJECT_START.search(text, found[2])
    if last is None or text.find("{", last[2]) != -1:
        raise _Unparsed(MALFORMED_JSON)
    return last


def _decode_at(text: str, pos: int) -> tuple[_Object, int, int] | None:
    """The object that starts at pos, with its start and end, or None if none decodes there.

    Decoding the whole remaining text at every "{" would cost time in proportion
    to the text's length, since a failed decode counts the lines before its
    error. So I decode a window that ends just after a line break instead. No
    JSON string, number, or literal can cross a line break, so a window that
    fails before its last character fails in the full text too, and one that
    succeeds gives the same object. Only a failure at the window's very end
    could change with more text; then the window grows.
    """
    size = _FIRST_WINDOW
    while True:
        cut = text.find("\n", pos + size)
        stop = len(text) if cut == -1 else cut + 1
        window = text[pos:stop]
        try:
            obj, end = _DECODER.raw_decode(window)
        except RecursionError:
            raise _Unparsed(NESTED_TOO_DEEP) from None
        except json.JSONDecodeError as e:
            if stop == len(text) or e.pos < len(window):
                return None
        except ValueError:  # NaN or Infinity, rejected by _reject_constant
            return None
        else:
            return obj, pos, pos + end
        size *= 4


def _check_alone(text: str, start: int, end: int) -> None:
    """Strict mode: only whitespace and one code fence may surround the object."""
    before = _BEFORE_OBJECT.fullmatch(text, 0, start)
    after = _AFTER_OBJECT.fullmatch(text, end)
    if before is None or after is None or bool(before[1]) != bool(after[1]):
        raise _Unparsed(TEXT_OUTSIDE_OBJECT)


def _check_fields(obj: _Object, allow_abstain: bool) -> Answer:
    if "abstain" in obj:
        abstain = _read_key(obj, "abstain")
        if not isinstance(abstain, bool):
            raise _Unparsed(ABSTAIN_NOT_BOOLEAN)
    elif allow_abstain:
        raise _Unparsed(MISSING_ABSTAIN)
    else:
        abstain = False

    if abstain:
        if "reason" not in obj:
            raise _Unparsed(MISSING_REASON)
        reason = _read_key(obj, "reason")
        if not isinstance(reason, str):
            raise _Unparsed(REASON_NOT_A_STRING)
        return Answer("abstain", reason=reason)

    if "sql" not in obj:
        raise _Unparsed(MISSING_SQL)
    sql = _read_key(obj, "sql")
    if not isinstance(sql, str):
        raise _Unparsed(SQL_NOT_A_STRING)
    sql = sql.strip()
    if sql.endswith(";"):
        sql = sql[:-1].rstrip()
    if not sql:
        raise _Unparsed(BLANK_SQL)
    return Answer("sql", sql=sql)


def _read_key(obj: _Object, key: str) -> object:
    if key in obj.repeated:
        raise _Unparsed(REPEATED_KEY)
    return obj[key]
