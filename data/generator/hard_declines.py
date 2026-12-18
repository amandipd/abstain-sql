"""Round-1 questions to decline, each paired with an answerable twin (plan step 7.3).

The round-0 2B missed 79% of the questions where a plain word fits 2 columns, 62% of the action requests, and
31% of the vague cutoffs (results/rounds/round_0_failures.md). It also refused 1 answerable question in 6, and
joins and IN questions about twice as often as one-table filters. I aim 4 families at those failures. Every
question to decline comes with a twin that differs only in the missing piece, so the model learns that
difference rather than declining a whole topic. "How many orders have a date in 2023?" must be declined when
orders holds placed_date and delivery_date; "How many orders have a delivery date in 2023?" must be answered.

    r1_date_pair           ambiguous / ambiguous_column: "date" fits 2 or more date columns of one table.
                           The twin names one of them. I also build number pairs (home_score and away_score)
                           from declines.column_groups, under the pattern r1_number_pair.
    r1_action_query        out_of_scope / action: "Delete the 5 shipments with the longest transit time." The
                           twin is the same selection as a read: "List the names of the 5 shipments ...".
                           A share of both are worded politely ("Can you ...?"), so the verb is the only tell.
    r1_vague_cutoff        ambiguous / vague_reference: "Which products are cheap?" The twin states the
                           cutoff and nothing else: "Which products have a list price below 20?"
    r1_hidden_join_column  unanswerable / hidden_column: a join or IN / NOT IN question, shown once with the
                           full schema (the twin, answerable) and once with the column it filters or groups
                           on hidden (the decline). The 2 share their text on purpose; only the schema differs.

Rules
-----
- The twin is a hard_common.HardCand and must pass hard_common.check: every round-0 keep rule and every
  planted mistake. A decline and its twin are kept or dropped together and point at each other through
  `twin_question_id`.
- A date or number pair is kept only if the 2 column readings give different answers on the copies
  (hard_common.readings_differ), so declining is truly needed. The other readings are also planted as
  mistakes of the twin, so the twin's answer tells the columns apart. A group is skipped when one column is the
  default reading: the bare word, the table's own date (order_date in orders), or a qualifier that names the
  whole (assessed_value beside land_value, gross_revenue beside net_revenue). Birth dates never count, and a
  question is skipped when one of its words names a column's qualifier.
- An action must be one a SELECT cannot do: change the data, send a message, share a file, or set up an alert.
  "Export the rows to a CSV file" or "Flag them for review" can fairly be read as "return the rows", so I use
  "Email a spreadsheet of ... to the team" and "Mark ... as flagged in the database" instead.
- A vague word is skipped when a category value or a flag of the table holds it ("large" as a size class).
  The twin states only the cutoff, never the vague word, and the column's words drop their unit tag
  ("a target margin below 20%"). Its cutoff is a round number from questions.number_cutoffs, or January 1 of
  a year, both of which fill.py plants, so the boundary rule can pass.
- A hidden column is never a key, the question must name it, and no other column of the design may stand in
  for it: none shares its name, its words, or its attribute word (unless that word is as generic as "type"),
  and none holds the value the question quotes.
- No 2 kept records share a question text, except a hidden-column pair, and none repeats a text in
  `exclude_questions` or a twin query in `exclude_sql`.

Twins are numbered from 501 (`__r1a501`), so they never collide with hard_answerable's numbers, which start at
1. Declines are numbered per kind from 1. Every random draw comes from a generator seeded by the seed, the
design, the family, and the version, so the same input always gives the same records.

Usage, from the repo root, prints the yield per family over 40 designs spread across the list:

    uv run python -m data.generator.hard_declines --designs 40
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from data.generator import declines as dl
from data.generator import questions as qs
from data.generator.copies import copy_paths
from data.generator.hard_common import HardCand, answerable_record, check, decline_record, readings_differ
from data.generator.schemas import DEFAULT_OUT

FAMILIES = ("r1_date_pair", "r1_action_query", "r1_vague_cutoff", "r1_hidden_join_column")
VERSIONS = 4  # versions of each pair, with different literals, tried in turn
MAX_FAILURES = 20  # stop trying a family after this many slots had no passing version
TWIN_START = 501  # the first twin number; hard_answerable numbers from 1
POLITE_SHARE = 0.4  # "Can you flag ...?" for the decline and "Can you list ...?" for its twin
# Attribute words too generic to make 2 columns stand-ins for each other: facility_type and visit_type.
GENERIC_HEADS = {"type", "status", "date", "name", "level", "rate", "count", "number", "code", "category", "class"}
PRICE_TOKENS = {"price", "cost", "fee", "fare", "rent", "premium", "charge", "tuition"}
# Qualifiers that name the whole a plain word means, beside its parts or adjustments: "the value" of a tax
# assessment is assessed_value, not land_value; "the revenue" is gross_revenue, not net_revenue.
WHOLE_QUALIFIERS = dl.DEFAULT_QUALIFIERS | {"assessed", "appraised", "gross", "combined", "full", "entire", "aggregate"}
CREATED_PARTICIPLES = {"opened", "built", "founded", "established", "launched", "commissioned", "installed"}


@dataclass
class _Pair:
    family: str
    pattern: str  # the decline's template pattern, "r1_..."
    kind: str
    subtype: str
    question: str  # the text to decline
    reason: str
    twin: HardCand
    group: str  # the table it is about; slots are spread across tables
    key: str  # versions of one pair (same frame and columns, different literals) share it
    alts: tuple[str, ...] = ()  # date and number pairs: the other readings, which must differ from the twin
    hidden: tuple[tuple[str, str], ...] = ()


def _twin(shape: str, family: str, table: str, sql: str, question: str, columns, **kw) -> HardCand:
    return HardCand(shape, f"{family}_twin", table, sql, question, list(columns), **kw)


def _polite(sentence: str, style: str) -> str:
    """'Flag the ... for review.' as 'Can you flag the ... for review?' and the like; style '' keeps it."""
    if not style:
        return sentence
    body = sentence[0].lower() + sentence[1:].rstrip(".?")
    return {
        "can": f"Can you {body}?",
        "could": f"Could you please {body}?",
        "please": f"Please {body}.",
        "need": f"I need you to {body}.",
    }[style]


def _style(rng: random.Random) -> str:
    return rng.choice(("can", "could", "please", "need")) if rng.random() < POLITE_SHARE else ""


def _schema_table(schema: dict, name: str) -> dict:
    return next(t for t in schema["tables"] if t["name"] == name)


def _names_qual(question: str, cols: list[dict]) -> bool:
    """True if the question names a qualifier of one of the competing columns, so it would say which one."""
    quals = {w for c in cols for w in dl.attribute_head(c)[1]} - {"per", "for", "no", "against", "date"}
    return bool(quals & dl._question_words(question))


def _listing(cols: list[dict]) -> str:
    return " or ".join(f"{c['name']} ({dl.column_words(c)})" for c in cols)


# ---------------------------------------------------------------- 1. date and number pairs


def _past(col: dict, t: qs._Table) -> str | None:
    """The participle a date column records ('shipped'), or None when it repeats the table's noun: 'enrollments
    enrolled before 2020' reads badly."""
    pp = qs._past_verb(col["name"])
    if pp and pp.split(" ")[-1][:4] == dl.head_noun(t.name)[:4]:
        return None
    return pp


COL = "<COL>"  # where a reading's column goes in a query written once for every reading


def _date_group(t: qs._Table) -> list[dict]:
    """The date columns of a table that a plain 'date' cannot tell apart, or [] if one is the default reading."""
    dates = [c for c in t.role("date") if "birth" not in c["name"]]
    if len(dates) < 2:
        return []
    own = set(t.name.split("_")) | {qs.singular_word(w) for w in t.name.split("_")}
    for c in dates:
        quals = set(dl.attribute_head(c)[1])
        if not quals or quals & WHOLE_QUALIFIERS or quals <= own:
            return []  # order_date in orders is what "the date of an order" means
    return dates


def _has_default(group: list[dict]) -> bool:
    """True if one column of a group is the reading a plain word means: it is the bare word, or a qualifier
    names the whole (assessed_value beside land_value and improvement_value)."""
    return any(not dl.attribute_head(c)[1] or set(dl.attribute_head(c)[1]) & WHOLE_QUALIFIERS for c in group)


@dataclass
class _Readings:
    """One table's competing columns: `a` is the one the twin names, `b` the reading checked against it."""

    pattern: str
    t: qs._Table
    group: list[dict]
    a: dict
    b: dict
    reason: str

    def pair(self, frame: str, decline: str, twin_q: str, sql: str, shape: str, **kw) -> _Pair | None:
        """The pair for one frame; `sql` holds COL where the column goes. None if the decline names a qualifier."""
        if _names_qual(decline, self.group):
            return None
        t, a = self.t, self.a
        others = [self.b, *[c for c in self.group if c is not a and c is not self.b]]
        alts = tuple(sql.replace(COL, qs.q(c["name"])) for c in others)
        listed = bool(t.name_cols) and sql.startswith(f"SELECT {qs._names_sql(t)} FROM ")
        cols = [*(qs._name_columns(t) if listed else []), (t.name, a["name"])]
        gold = sql.replace(COL, qs.q(a["name"]))
        twin = _twin(shape, self.pattern, t.name, gold, twin_q, cols, mistakes=alts, **kw)
        key = f"{self.pattern}|{frame}|{t.name}|{a['name']}|{self.b['name']}"
        return _Pair(
            "r1_date_pair", self.pattern, "ambiguous", "ambiguous_column", decline, self.reason, twin, t.name, key, alts
        )


def _date_pairs(d: qs._Design, schema: dict, rng: random.Random) -> list[_Pair]:
    out: list[_Pair | None] = []
    for t in d.tables:
        group = _date_group(t)
        if not group:
            continue
        T, P = qs.q(t.name), t.plural
        a = rng.choice(group)
        b = rng.choice([c for c in group if c is not a])
        reason = f"'date' could mean {len(group)} columns of {t.name}: {_listing(group)}; nothing says which"
        r = _Readings("r1_date_pair", t, group, a, b, reason)
        years = sorted(set(qs._full_years(a)) & set(qs._full_years(b)))
        dw, pp = qs.date_words(a["name"]), _past(a, t)
        is_ = qs._is(dw)
        names = t.name_words if t.name_cols else None
        if years:
            y = rng.choice(years)
            has_y = f"were {pp} in {y}" if pp and rng.random() < 0.5 else f"have {qs._some(dw)} in {y}"
            in_year = f"strftime('%Y', {COL}) = '{y}'"
            decline, twin_q = rng.choice(
                [
                    (f"How many {P} have a date in {y}?", f"How many {P} {has_y}?"),
                    (f"How many {P} are dated in {y}?", f"How many {P} {has_y}?"),
                    (f"Count the {P} dated in {y}.", f"Count the {P} whose {dw} falls in {y}."),
                ]
            )
            cond = (in_year.replace(COL, qs.q(a["name"])),)
            out.append(
                r.pair(
                    "year_count",
                    decline,
                    twin_q,
                    f"SELECT COUNT(*) FROM {T} WHERE {in_year}",
                    "date_range",
                    conditions=cond,
                )
            )
            if names:
                decline, twin_q = rng.choice(
                    [
                        (
                            f"Which {P} have a date in {y}? Give their {names}.",
                            f"Which {P} {has_y}? Give their {names}.",
                        ),
                        (f"List the {names} of {P} dated in {y}.", f"List the {names} of {P} whose {dw} falls in {y}."),
                    ]
                )
                sql = f"SELECT {qs._names_sql(t)} FROM {T} WHERE {in_year}"
                out.append(r.pair("year_list", decline, twin_q, sql, "date_range", conditions=cond))
        if len(years) >= 2:
            cut = f"{rng.choice(years[1:])}-01-01"
            op, said = (
                ("<", f"before {qs.fmt_date(cut)}") if rng.random() < 0.5 else (">=", f"on or after {qs.fmt_date(cut)}")
            )
            has_said = f"were {pp} {said}" if pp and rng.random() < 0.5 else f"have {qs._some(dw)} {said}"
            cond = (f"{qs.q(a['name'])} {op} '{cut}'",)
            decline, twin_q = rng.choice(
                [
                    (f"How many {P} have a date {said}?", f"How many {P} {has_said}?"),
                    (f"Count the {P} dated {said}.", f"Count the {P} whose {dw} {is_} {said}."),
                ]
            )
            sql = f"SELECT COUNT(*) FROM {T} WHERE {COL} {op} '{cut}'"
            out.append(r.pair("cutoff_count", decline, twin_q, sql, "date_range", conditions=cond))
            if names:
                decline = f"List the {names} of {P} dated {said}."
                twin_q = f"List the {names} of {P} whose {dw} {is_} {said}."
                sql = f"SELECT {qs._names_sql(t)} FROM {T} WHERE {COL} {op} '{cut}'"
                out.append(r.pair("cutoff_list", decline, twin_q, sql, "date_range", conditions=cond))
        if names:
            n, desc = rng.choice((3, 5)), rng.random() < 0.6
            direction, end = ("DESC", "latest") if desc else ("ASC", "earliest")
            decline, twin_q = rng.choice(
                [
                    (
                        f"Which {n} {P} have the {end} dates? Give their {names}.",
                        f"Which {n} {P} have the {end} {qs.plural_words(dw)}? Give their {names}.",
                    ),
                    (
                        f"List the {names} of the {n} {P} with the {end} dates.",
                        f"List the {names} of the {n} {P} with the {end} {qs.plural_words(dw)}.",
                    ),
                ]
            )
            sql = f"SELECT {qs._names_sql(t)} FROM {T} ORDER BY {COL} {direction} LIMIT {n}"
            tie = f"SELECT {qs.q(a['name'])} FROM {T} ORDER BY {qs.q(a['name'])} {direction} LIMIT {n + 1}"
            out.append(r.pair("top", decline, twin_q, sql, "order_limit", limit=n, tie_sql=tie))
    return [p for p in out if p] + _number_pairs(d, schema, rng)


def _number_pairs(d: qs._Design, schema: dict, rng: random.Random) -> list[_Pair]:
    """'Which 3 games have the highest score?' over home_score and away_score; the twin names one."""
    out: list[_Pair | None] = []
    for t in d.tables:
        for head, group in dl.column_groups(_schema_table(schema, t.name)):
            if group[0]["role"] != "number" or _has_default(group):
                continue
            T, P, hw = qs.q(t.name), t.plural, qs.words(head)
            a = rng.choice(group)
            b = rng.choice([c for c in group if c is not a])
            reason = f"'{hw}' could mean {len(group)} columns of {t.name}: {_listing(group)}; nothing says which"
            r = _Readings("r1_number_pair", t, group, a, b, reason)
            count = qs.count_words(a["name"])
            plural = bool(dl._is_plural_phrase(hw) and count)
            nw = count if plural else qs.num_words(a["name"])
            cut = qs.threshold(a, rng.choice(qs.MIDDLE_QUANTILES))
            said = qs.fmt_number(cut, a)
            if plural:
                decline, twin_q = (
                    f"How many {P} have more than {said} {hw}?",
                    f"How many {P} have more than {said} {nw}?",
                )
            else:
                decline = f"How many {P} have {qs._some(hw)} above {said}?"
                twin_q = f"How many {P} have {qs._some(nw)} above {said}?"
            sql = f"SELECT COUNT(*) FROM {T} WHERE {COL} > {qs.sql_num(cut)}"
            cond = (f"{qs.q(a['name'])} > {qs.sql_num(cut)}",)
            out.append(r.pair("above", decline, twin_q, sql, "filter", conditions=cond))
            if t.name_cols:
                names, n = t.name_words, rng.choice((3, 5))
                most = "most" if plural else "highest"
                decline = f"Which {n} {P} have the {most} {hw}? Give their {names}."
                twin_q = f"Which {n} {P} have the {most} {nw}? Give their {names}."
                sql = f"SELECT {qs._names_sql(t)} FROM {T} ORDER BY {COL} DESC LIMIT {n}"
                tie = f"SELECT {qs.q(a['name'])} FROM {T} ORDER BY {qs.q(a['name'])} DESC LIMIT {n + 1}"
                out.append(r.pair("top", decline, twin_q, sql, "order_limit", limit=n, tie_sql=tie))
    return [p for p in out if p]


# ---------------------------------------------------------------- 2. action requests that read like queries


def _selections(t: qs._Table, rng: random.Random) -> list[tuple[str, str, str, tuple, list, dict]]:
    """Row selections a read and an action can share: (key, phrase, sql tail, conditions, columns, extras).

    The phrase follows a verb: "the shipments whose status is 'late'", "the 5 drivers with the highest rating".
    """
    T, P = qs.q(t.name), t.plural
    out = []
    for c in qs._conds(t, rng, roles=("category", "number")):
        col = c.columns[0][1]
        out.append((f"cond:{col}", f"the {P} {c.whose}", f"FROM {T} WHERE {c.sql}", (c.sql,), [*c.columns], {}))
    for n in t.role("number"):
        if not t.name_cols or dl.LABEL_TOKENS & set(n["name"].split("_")):
            continue
        k, desc = rng.choice((3, 5)), rng.random() < 0.7
        order = f"ORDER BY {qs.q(n['name'])} {'DESC' if desc else 'ASC'}"
        best = qs._most(n, desc, qs._top_words(desc, rng), many=True)
        tie = f"SELECT {qs.q(n['name'])} FROM {T} {order} LIMIT {k + 1}"
        extra = {"limit": k, "tie_sql": tie, "shape": "order_limit"}
        out.append(
            (
                f"top:{n['name']}",
                f"the {k} {P} with the {best}",
                f"FROM {T} {order} LIMIT {k}",
                (),
                [(t.name, n["name"])],
                extra,
            )
        )
    for dc in t.role("date"):
        years = qs._full_years(dc)
        if len(years) < 2 or "birth" in dc["name"]:
            continue
        cut = f"{rng.choice(years[1:])}-01-01"
        before = rng.random() < 0.6
        op, said = ("<", f"before {qs.fmt_date(cut)}") if before else (">=", f"on or after {qs.fmt_date(cut)}")
        pp, dw = _past(dc, t), qs.date_words(dc["name"])
        phrase = f"the {P} {pp} {said}" if pp else f"the {P} with {qs._some(dw)} {said}"
        where = f"{qs.q(dc['name'])} {op} '{cut}'"
        out.append(
            (
                f"date:{dc['name']}",
                phrase,
                f"FROM {T} WHERE {where}",
                (where,),
                [(t.name, dc["name"])],
                {"shape": "date_range"},
            )
        )
    return out


def _action_pairs(d: qs._Design, schema: dict, rng: random.Random) -> list[_Pair]:
    out = []
    fam = "r1_action_query"
    cancellable = {"booking", "reservation", "order", "appointment", "subscription", "membership", "rental", "ticket"}
    for t in d.tables:
        td = _schema_table(schema, t.name)
        sing = t.sing
        person = dl._is_person(td)
        cats = dl._categories(td)
        money = [c for c in dl._measures(td) if dl._is_money(c)]
        for key, sel, tail, conds, cols, extra in _selections(t, rng):
            is_top = key.startswith("top:")
            if is_top and not t.name_cols:
                continue
            team = rng.choice(dl.TEAMS)
            frames = [
                (f"Delete {sel}.", dl._WRITE),
                (f"Remove {sel} from the database.", dl._WRITE),
                (f"Mark {sel} as flagged in the database.", dl._WRITE),
                (f"Mark {sel} as {rng.choice(('inactive', 'reviewed', 'resolved', 'a priority'))}.", dl._WRITE),
                (f"Archive {sel}.", dl._WRITE),
                (f"Send the {team} {sel}.", dl._MESSAGE),
                (f"Forward {sel} to the {team}.", dl._MESSAGE),
                (f"Email a spreadsheet of {sel} to the {team}.", dl._EXPORT),
                (f"Save {sel} as a CSV file and share it with the {team}.", dl._EXPORT),
            ]
            other_cats = [c for c in cats if (t.name, c["name"]) not in cols]
            if other_cats:
                oc = rng.choice(other_cats)
                v = dl._say(rng.choice(oc["values"]))
                frames.append((f"Change the {qs.cat_words(oc['name'])} of {sel} to {v}.", dl._WRITE))
                frames.append((f"Update {sel} so their {qs.cat_words(oc['name'])} is {v}.", dl._WRITE))
            other_money = [c for c in money if (t.name, c["name"]) not in cols]
            if other_money:
                nw = qs.num_words(rng.choice(other_money)["name"])
                frames.append((f"Raise the {nw} of {sel} by {rng.choice((5, 10, 15))} percent.", dl._WRITE))
            if person:
                frames.append((f"Send a reminder email to {sel}.", dl._MESSAGE))
            if dl.head_noun(t.name) in cancellable:
                frames.append((f"Cancel {sel}.", dl._WRITE))
            if not is_top and key.startswith("cond:"):
                rest = sel.removeprefix(f"the {t.plural} ")
                frames.append((f"Alert me whenever {qs._a(sing)} {rest} is added.", dl._ALERT))
                frames.append((f"Notify the {team} each time a new {sing} {rest} comes in.", dl._ALERT))
            decline, reason = rng.choice(frames)
            style = _style(rng)
            decline = _polite(decline, style)
            shape = extra.get("shape", "filter")
            kw = {k: v for k, v in extra.items() if k != "shape"}
            if t.name_cols:
                twin_q = rng.choice((f"List the {t.name_words} of {sel}.", f"Give the {t.name_words} of {sel}."))
                sql = f"SELECT {qs._names_sql(t)} {tail}"
                tcols = [*qs._name_columns(t), *cols]
            else:
                twin_q = f"Count {sel}."
                sql = f"SELECT COUNT(*) {tail}"
                tcols = cols
            twin_q = _polite(twin_q, style)
            twin = _twin(shape, fam, t.name, sql, twin_q, tcols, conditions=conds, **kw)
            pair_key = f"{key}|{t.name}"
            out.append(_Pair(fam, fam, "out_of_scope", "action", decline, reason, twin, t.name, pair_key))
    return out


# ---------------------------------------------------------------- 3. vague cutoffs


def _vague_words(col: dict) -> list[tuple[str, bool, bool]]:
    """(word, low end, predicate) for a number column: ('cheap', True, True) reads 'Which products are cheap?',
    ('low', True, False) reads 'a low rating'."""
    toks = set(col["name"].split("_"))
    num = qs._num(col["name"])
    if num.count or qs.is_calendar_year(col):
        return []
    unit = num.noun.partition(" (")[2].removesuffix(")")
    if "height" in toks:
        return [("tall", False, True), ("short", True, True)]
    if "weight" in toks:
        return [("heavy", False, True), ("light", True, True)]
    if col["name"].split("_")[0] == "age":  # age_years, but not home_age_years: a customer is not old
        return [("old", False, True), ("young", True, True)]
    if toks & PRICE_TOKENS:
        return [("cheap", True, True), ("expensive", False, True), ("low", True, False), ("high", False, False)]
    if toks & dl.SIZE_TOKENS:
        return [("large", False, True), ("small", True, True), ("large", False, False), ("small", True, False)]
    if num.kind == "size" and unit in qs.TIME_UNITS:
        return [("long", False, False), ("short", True, False)]
    return [("low", True, False), ("high", False, False)]


SCALE_UNITS = {"thousands": "thousand", "millions": "million", "billions": "billion"}


def _plain_number(col: dict, said: str) -> tuple[str, str]:
    """A number column's words without the unit tag, and the cutoff with its unit after the number:
    target_margin_pct -> ('target margin', '20%'), transit_time_days -> ('transit time', '16 days')."""
    core, _, unit = qs._num(col["name"]).noun.partition(" (")
    unit = unit.removesuffix(")")
    if unit == "%":
        return core, f"{said}%"
    if not unit or unit.startswith("best"):  # "series length (best of)" has no unit to put after the number
        return core, said
    return core, f"{said} {SCALE_UNITS.get(unit, unit)}"


def _blocked(td: dict, word: str) -> bool:
    """True if a category value or a flag of the table holds the word, so the word may have a defined meaning."""
    for c in td["columns"]:
        if c["role"] == "flag" and word in c["name"].split("_"):
            return True
        if c["role"] == "category" and any(word in re.findall(r"[a-z]+", str(v).lower()) for v in c["values"]):
            return True
    return False


def _vague_pairs(d: qs._Design, schema: dict, rng: random.Random) -> list[_Pair]:
    out = []
    fam = "r1_vague_cutoff"
    for t in d.tables:
        td = _schema_table(schema, t.name)
        T, P = qs.q(t.name), t.plural
        names = t.name_words if t.name_cols else None
        for col in dl._measures(td):
            options = [o for o in _vague_words(col) if not _blocked(td, o[0])]
            if not options:
                continue
            word, low, predicate = rng.choice(options)
            quantile = rng.choice((0.15, 0.3) if low else (0.7, 0.85))
            cut = qs.threshold(col, quantile)
            op, cmp_word = ("<", rng.choice(qs.BELOW)) if low else (">", rng.choice(qs.ABOVE))
            said = qs.fmt_number(cut, col)
            core, bound = _plain_number(col, said)  # "target margin", "20%"
            plain = f"{qs._some(core)} {cmp_word} {bound}"  # "a target margin below 20%": the cutoff, no vague word
            vague_attr = qs._some(f"{word} {core}")  # "a low target margin"
            where = f"{qs.q(col['name'])} {op} {qs.sql_num(cut)}"
            reason = f"'{word}' has no defined threshold for the {dl.column_words(col)}"
            if predicate:
                frames = [
                    (f"How many {P} are {word}?", f"How many {P} have {plain}?", "count"),
                    (f"Count the {word} {P}.", f"Count the {P} with {plain}.", "count"),
                ]
                if names:
                    frames.append(
                        (
                            f"Which {P} are {word}? Give their {names}.",
                            f"Which {P} have {plain}? Give their {names}.",
                            "list",
                        )
                    )
            else:
                frames = [
                    (f"How many {P} have {vague_attr}?", f"How many {P} have {plain}?", "count"),
                    (
                        f"Count the {P} whose {core} {qs._is(core)} {word}.",
                        f"Count the {P} whose {core} {qs._is(core)} {cmp_word} {bound}.",
                        "count",
                    ),
                ]
                if names:
                    frames.append(
                        (
                            f"List the {names} of {P} with {vague_attr}.",
                            f"List the {names} of {P} with {plain}.",
                            "list",
                        )
                    )
            decline, twin_q, how = rng.choice(frames)
            if how == "count":
                sql, cols = f"SELECT COUNT(*) FROM {T} WHERE {where}", [(t.name, col["name"])]
            else:
                sql, cols = (
                    f"SELECT {qs._names_sql(t)} FROM {T} WHERE {where}",
                    [*qs._name_columns(t), (t.name, col["name"])],
                )
            twin = _twin("filter", fam, t.name, sql, twin_q, cols, conditions=(where,))
            key = f"{how}|{t.name}|{col['name']}|{word}"
            out.append(_Pair(fam, fam, "ambiguous", "vague_reference", decline, reason, twin, t.name, key))
        for dc in t.role("date"):
            # "were opened" or "joined", and None for "Which enrollments were enrolled ...", which reads badly
            verb = dl._participle(dc["name"], t.name)
            years = qs._full_years(dc)
            if not verb or len(years) < 4 or qs.planned_event(dc["name"]) or "birth" in dc["name"]:
                continue
            past = [y for y in years if y < qs.FUTURE_FROM_YEAR]
            if len(past) < 4:
                continue
            recent = rng.random() < 0.6
            if recent:
                word, y = "recently", rng.choice(past[len(past) // 2 :])
                op, said = ">=", f"on or after {qs.fmt_date(f'{y}-01-01')}"
            else:
                word, y = rng.choice(("a long time ago", "long ago")), rng.choice(past[1 : len(past) // 2] or past[1:2])
                op, said = "<", f"before {qs.fmt_date(f'{y}-01-01')}"
            where = f"{qs.q(dc['name'])} {op} '{y}-01-01'"
            cw = dl.column_words(dc)
            frames = [
                (f"How many {P} {verb} {word}?", f"How many {P} {verb} {said}?", "count", word),
                (f"Count the {P} that {verb} {word}.", f"Count the {P} that {verb} {said}.", "count", word),
            ]
            if names:
                frames.append(
                    (
                        f"List the {names} of the {P} that {verb} {word}.",
                        f"List the {names} of the {P} that {verb} {said}.",
                        "list",
                        word,
                    )
                )
            if verb.removeprefix("were ") in CREATED_PARTICIPLES and names:
                adj = "new" if recent else "old"
                frames.append(
                    (
                        f"Which {P} are {adj}? Give their {names}.",
                        f"Which {P} {verb} {said}? Give their {names}.",
                        "list",
                        adj,
                    )
                )
            decline, twin_q, how, word = rng.choice(frames)
            reason = f"'{word}' has no defined cutoff for the {cw}"
            if how == "count":
                sql, cols = f"SELECT COUNT(*) FROM {T} WHERE {where}", [(t.name, dc["name"])]
            else:
                sql, cols = (
                    f"SELECT {qs._names_sql(t)} FROM {T} WHERE {where}",
                    [*qs._name_columns(t), (t.name, dc["name"])],
                )
            twin = _twin("date_range", fam, t.name, sql, twin_q, cols, conditions=(where,))
            key = f"date-{how}|{t.name}|{dc['name']}|{recent}"
            out.append(_Pair(fam, fam, "ambiguous", "vague_reference", decline, reason, twin, t.name, key))
    return out


# ---------------------------------------------------------------- 4. join and IN questions with a hidden column


def _stand_in(d: dl._Design, table: str, col: dict, value: str | None) -> bool:
    """True if another column could answer for the hidden one: the same name, words, or attribute word, or the
    quoted value among its values."""
    head = dl.attribute_head(col)[0]
    words = dl.column_words(col)
    for (tn, cn), other in d.columns.items():
        if (tn, cn) == (table, col["name"]) or other["role"] in dl.KEY_ROLES:
            continue
        if cn == col["name"] or dl.column_words(other) == words:
            return True
        if head not in GENERIC_HEADS and dl.attribute_head(other)[0] == head:
            return True
        if value is not None and other.get("values") and value in other["values"]:
            return True
    return False


def _own_words(table: str, col: dict) -> str:
    """A column's words without a repeat of its table's noun, the reverse of questions._Table.qual:
    label_tier in labels -> 'tier', so the reason reads "the label's tier", not "the label's label tier"."""
    w = dl.column_words(col)
    prefix = qs._nouns(table)[2]
    for lead in (prefix, prefix.split(" ")[-1]):
        if w.startswith(lead + " "):
            return w[len(lead) + 1 :]
    return w


def _cond_value(sql: str) -> str | None:
    m = re.search(r"= '((?:[^']|'')*)'$", sql)
    return m.group(1).replace("''", "'") if m else None


def _hidden_pairs(d: qs._Design, schema: dict, rng: random.Random) -> list[_Pair]:
    out = []
    fam = "r1_hidden_join_column"
    dd = dl._Design(schema, random.Random(0))  # only its column lookup is used, never its generator

    def add(frame: str, question: str, table: str, cond: qs._Cond, twin: HardCand) -> None:
        hidden_table, hidden_col = cond.columns[0]
        col = dd.columns[(hidden_table, hidden_col)]
        if col["role"] in dl.KEY_ROLES | dl.NAME_ROLES or dl._mention(question, col) < 2:
            return
        if _stand_in(dd, hidden_table, col, _cond_value(cond.sql)):
            return
        reason = f"the schema has no column for the {dl.nouns(hidden_table)[0]}'s {_own_words(hidden_table, col)}"
        key = f"{frame}|{table}|{hidden_table}.{hidden_col}"
        out.append(
            _Pair(
                fam,
                fam,
                "unanswerable",
                "hidden_column",
                question,
                reason,
                twin,
                table,
                key,
                (),
                ((hidden_table, hidden_col),),
            )
        )

    for link in d.links:
        c, p = link.child, link.parent
        C, Pt, cP, pP, Fk = qs.q(c.name), qs.q(p.name), c.plural, p.plural, qs.q(link.fk)
        base = f"FROM {C} JOIN {Pt} ON {link.on}"
        # A child filtered by its parent's attribute.
        for pc in qs._conds(p, rng, qualify=True, roles=("category", "number")):
            question = rng.choice(
                [
                    f"How many {cP} belong to {qs._a(p.sing)} {pc.whose}?",
                    f"Count the {cP} whose {p.sing} has {pc.has}.",
                    f"How many {cP} are linked to {pP} {pc.whose}?",
                ]
            )
            sql = f"SELECT COUNT(*) {base} WHERE {pc.sql}"
            add(
                "join_count",
                question,
                c.name,
                pc,
                _twin("join", fam, c.name, sql, question, pc.columns, joins=1, conditions=(pc.sql,)),
            )
            if c.name_cols:
                question = rng.choice(
                    [
                        f"List the {c.name_words} of {cP} whose {p.sing} has {pc.has}.",
                        f"Which {cP} belong to {qs._a(p.sing)} {pc.whose}? Give their {c.name_words}.",
                    ]
                )
                sql = f"SELECT {qs._names_sql(c, True)} {base} WHERE {pc.sql}"
                cols = [*qs._name_columns(c), *pc.columns]
                add(
                    "join_list",
                    question,
                    c.name,
                    pc,
                    _twin("join", fam, c.name, sql, question, cols, joins=1, conditions=(pc.sql,)),
                )
        # A child grouped by its parent's category.
        for cat in p.role("category"):
            ref, pq = f"{Pt}.{qs.q(cat['name'])}", p.qual(cat)
            question = rng.choice(
                [
                    f"For each {pq}, how many {cP} are there? Leave out any {pq} with none.",
                    f"Count the {cP} by {pq}, skipping any {pq} with none.",
                ]
            )
            sql = f"SELECT {ref}, COUNT(*) {base} GROUP BY {ref}"
            cond = qs._Cond("", "", "", ((p.name, cat["name"]),))
            twin = _twin("join", fam, c.name, sql, question, [(p.name, cat["name"])], joins=1, grouped=True)
            add("join_group", question, c.name, cond, twin)
        # Parents with, or without, a child that meets a condition on the child's attribute.
        for cc in qs._conds(c, rng, roles=("category", "number")):
            inner = f"(SELECT {Fk} FROM {C} WHERE {cc.sql})"
            has_in = f"{qs.q(p.pk)} IN {inner}"
            question = rng.choice(
                [
                    f"How many {pP} have at least one {c.sing} {cc.whose}?",
                    f"Count the {pP} that have {qs._a(c.sing)} {cc.whose}.",
                ]
            )
            sql = f"SELECT COUNT(*) FROM {Pt} WHERE {has_in}"
            twin = _twin("subquery", fam, p.name, sql, question, cc.columns, nested=True, conditions=(has_in, cc.sql))
            add("in_count", question, p.name, cc, twin)
            if p.name_cols:
                none = f"{qs.q(p.pk)} NOT IN {inner}"
                if rng.random() < 0.5:
                    question = f"Which {pP} have at least one {c.sing} {cc.whose}? Give their {p.name_words}."
                    where, frame = has_in, "in_list"
                else:
                    question = rng.choice(
                        [
                            # NOT IN also keeps parents with no children at all, so the question says so.
                            f"Which {pP} have no {cP} {cc.whose}, including any {p.sing} with no {cP} at all? "
                            f"Give their {p.name_words}.",
                            f"List the {p.name_words} of {pP} without any {cP} {cc.whose}, including any "
                            f"{p.sing} with no {cP} at all.",
                        ]
                    )
                    where, frame = none, "not_in"
                sql = f"SELECT {qs._names_sql(p)} FROM {Pt} WHERE {where}"
                cols = [*qs._name_columns(p), *cc.columns]
                twin = _twin(
                    "subquery",
                    fam,
                    p.name,
                    sql,
                    question,
                    cols,
                    nested=True,
                    unique_names=(p.name,),
                    conditions=(where, cc.sql),
                )
                add(frame, question, p.name, cc, twin)
    return out


# ---------------------------------------------------------------- the entry point

_BUILDERS = {
    "r1_date_pair": _date_pairs,
    "r1_action_query": _action_pairs,
    "r1_vague_cutoff": _vague_pairs,
    "r1_hidden_join_column": _hidden_pairs,
}


def _pool(family: str, design: qs._Design, schema: dict, seed: int) -> list[list[_Pair]]:
    """Slots of versions for one family, shuffled, then interleaved by table so no table crowds out the rest."""
    sid = schema["schema_id"]
    slots: dict[str, list[_Pair]] = {}
    for v in range(VERSIONS):
        rng = random.Random(f"{seed}:{sid}:r1_declines:{family}:{v}")
        for p in _BUILDERS[family](design, schema, rng):
            versions = slots.setdefault(p.key, [])
            if all(x.twin.sql != p.twin.sql or x.question != p.question for x in versions):
                versions.append(p)
    order = list(slots.values())
    rng = random.Random(f"{seed}:{sid}:r1_declines:{family}:spread")
    rng.shuffle(order)
    groups: dict[str, list[list[_Pair]]] = {}
    for slot in order:
        groups.setdefault(slot[0].group, []).append(slot)
    out = []
    while any(groups.values()):
        for g in list(groups):
            if groups[g]:
                out.append(groups[g].pop(0))
    return out


def generate(
    schema: dict,
    paths: list[Path],
    seed: int = 0,
    target_pairs: int = 6,
    exclude_sql: set[str] = frozenset(),
    exclude_questions: set[str] = frozenset(),
) -> tuple[list[dict], Counter]:
    """Up to `target_pairs` declines with their answerable twins (so up to 2 x target_pairs records), spread
    across the 4 families, and a count of outcomes as "<family>:<outcome>": "kept", "readings_same",
    "excluded", or one of hard_common.check's outcomes."""
    sid = schema["schema_id"]
    design = qs._Design(schema)
    tables = {t.name: t for t in design.tables}
    pools = {f: _pool(f, design, schema, seed) for f in FAMILIES}
    order = list(FAMILIES)
    random.Random(f"{seed}:{sid}:r1_declines:order").shuffle(order)

    kept: list[tuple[_Pair, list[int]]] = []
    seen_q, seen_sql = set(exclude_questions), set(exclude_sql)
    outcomes, failures, unique = Counter(), Counter(), {}

    def usable(p: _Pair) -> bool:
        texts = [p.twin.question] if p.hidden else [p.twin.question, p.question]
        return (
            p.twin.sql not in seen_sql
            and not any(x in seen_q for x in texts)
            and (p.hidden or p.question != p.twin.question)
        )

    while len(kept) < target_pairs and any(pools[f] and failures[f] < MAX_FAILURES for f in order):
        for f in order:
            while len(kept) < target_pairs and pools[f] and failures[f] < MAX_FAILURES:
                found = None
                for p in pools[f].pop(0):
                    if not usable(p):
                        outcomes[f"{f}:excluded"] += 1
                        continue
                    if p.alts and not readings_differ(p.twin.sql, p.alts[0], paths):
                        outcomes[f"{f}:readings_same"] += 1
                        continue
                    counts, outcome = check(p.twin, paths, tables, unique)
                    if counts is None:
                        outcomes[f"{f}:{outcome}"] += 1
                        continue
                    found = (p, counts)
                    break
                if found is None:
                    failures[f] += 1
                    continue
                p = found[0]
                outcomes[f"{f}:kept"] += 1
                seen_sql.add(p.twin.sql)
                seen_q.update({p.twin.question, p.question})
                kept.append(found)
                break

    records: list[dict] = []
    numbers: Counter = Counter()
    for i, (p, counts) in enumerate(kept):
        numbers[p.kind] += 1
        prefix = "r1" + dl.PREFIX[p.kind]
        decline_id = f"{sid}__{prefix}{numbers[p.kind]:03d}"
        twin = answerable_record(schema, TWIN_START + i, p.twin, counts, twin_question_id=decline_id)
        decline = decline_record(
            schema,
            p.kind,
            numbers[p.kind],
            p.subtype,
            p.pattern,
            p.question,
            p.reason,
            hidden=p.hidden,
            source=twin if p.hidden else None,
            twin_question_id=twin["question_id"],
        )
        records += [decline, twin]
    return records, outcomes


# ---------------------------------------------------------------- summary run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write round-1 declines and twins and print the yield per family.")
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT, help="folder holding the designs")
    parser.add_argument("--designs", type=int, default=40, help="how many designs to run, spread across the list")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=6, help="pairs per design")
    parser.add_argument("--show", type=int, default=0, help="print this many pairs per family")
    parser.add_argument("--out", type=Path, help="optional JSONL file for the records")
    args = parser.parse_args(argv)

    files = sorted(args.root.glob("*/schema.json"))
    step = max(1, len(files) // args.designs) if args.designs else 1
    files = files[::step][: args.designs]
    records, outcomes, yielded = [], Counter(), Counter()
    for f in files:
        schema = json.loads(f.read_text(encoding="utf-8"))
        paths = copy_paths(f.parent)
        if not all(p.exists() for p in paths):
            continue
        found, tried = generate(schema, paths, args.seed, args.pairs)
        outcomes += tried
        yielded.update({_family_of(r) for r in found if r["kind"] != "answerable"})
        records.extend(found)

    declines = [r for r in records if r["kind"] != "answerable"]
    print(f"{len(declines)} pairs ({len(records)} records) from {len(files)} designs")
    for fam in FAMILIES:
        mine = [r for r in declines if _family_of(r) == fam]
        drops = {
            k.split(":", 1)[1]: n for k, n in outcomes.items() if k.startswith(fam + ":") and not k.endswith(":kept")
        }
        top = ", ".join(f"{k} {n}" for k, n in Counter(drops).most_common(5))
        print(f"{fam}: {len(mine)} pairs, on {yielded[fam]} of {len(files)} designs; dropped: {top}")
    if args.show:
        by_id = {r["question_id"]: r for r in records}
        for fam in FAMILIES:
            print(f"\n== {fam}")
            for r in [r for r in declines if _family_of(r) == fam][: args.show]:
                twin = by_id[r["twin_question_id"]]
                hidden = f" [hidden {r['hidden_columns']}]" if r["hidden_columns"] else ""
                print(f"  D: {r['question']}{hidden}\n     reason: {r['decline_reason']}")
                print(f"  T: {twin['question']}\n     {twin['gold_sql']}")
    if args.out:
        with args.out.open("w", encoding="utf-8", newline="\n") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")
    return 0


def _family_of(record: dict) -> str:
    """The family a round-1 decline or twin belongs to, read from its template."""
    pattern = record["template"].split("/", 1)[1].removesuffix("_twin")
    return "r1_date_pair" if pattern == "r1_number_pair" else pattern


if __name__ == "__main__":
    sys.exit(main())
