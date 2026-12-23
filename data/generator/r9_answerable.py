"""Harder answerable questions for the 9B's round-0 pile (the 9B repair of plan step 7.3).

GRPO learns only from a question whose 8 sampled answers score differently. The untrained Qwen3.5-9B got 2,468 of
3,200 round-0 answerable training questions right on all 8 samples, so those taught it nothing. On dev its wrong
SQL bunched in group_by (11 of 233 wrong) and subquery (7 of 228). Round 1's families (hard_answerable.py) aimed
at the 2B's failures; I wrote these new families, SQL first, aimed at patterns a strong model still gets wrong:

    r9_avg_of_counts      the average number of children per parent, counting parents with none as 0
    r9_share              the percentage or fraction of rows that meet a condition, overall or in each group
    r9_by_year            counts or totals by the calendar year of a date column (strftime)
    r9_by_month           counts or totals by calendar month inside a window of whole years
    r9_days_between       rows whose 2 dates sit more than N days apart, or the average gap (julianday)
    r9_both               parents with a child meeting A and a child meeting B, one child or 2
    r9_neither            parents with no child meeting A and no child meeting B
    r9_above_group_avg    rows above the average of their own category or their own parent
    r9_nth_highest        the row with the 2nd or 3rd highest value, overall or in each group
    r9_count_distinct     how many different parents, or parent attribute values, a filtered child set reaches

Every candidate carries planted mistakes (hard_common.HardCand), the wrong query a careful-looking model writes:
averaging only the parents that have children, integer division, grouping by the full date, subtracting date
strings, one child that meets both conditions, the overall average instead of the group's, an OFFSET off by one.
hard_common.check keeps a candidate only if it passes every round-0 keep rule and the reward's checker judges
every mistake wrong on copies 1 to 5.

The ids read `<schema_id>__r9a001` upward, with `round` 0, since this pile replaces the 9B's round 0. The sibling
module r9_declines.py numbers its records from 501, so this module stops at 500. Templates are
`<shape>/r9_<pattern>`, with round 0's shape names (questions.SHAPES).

Usage, from the repo root, prints the yield per family over a sample of training designs:

    uv run python -m data.generator.r9_answerable --designs 40
    uv run python -m data.generator.r9_answerable --designs 0    # every training design
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from data import make_splits
from data.generator import hard_answerable as ha
from data.generator import hard_common as hc
from data.generator import questions as qs
from data.generator.copies import copy_paths
from data.generator.hard_answerable import _conds, _links, _poss_of, _qual, _rankable, design
from data.generator.hard_common import HardCand
from data.generator.questions import (
    _a,
    _agg_phrase,
    _Design,
    _have_vs,
    _is,
    _most,
    _name_columns,
    _names_sql,
    _pick,
    _side,
    _some,
    _the_avg,
    _top_words,
    article,
    cat_words,
    date_words,
    fmt_date,
    num_words,
    plural_words,
    q,
)
from data.generator.schemas import DEFAULT_OUT

ID_PREFIX = "r9"
ROUND = 0  # this pile replaces the 9B's round 0
MAX_NUMBER = 500  # r9_declines.py numbers its records from 501
DEFAULT_TARGET = 16
VERSIONS = 8  # versions of each query, with different literals and cutoffs, tried in turn
MAX_FAILURES_PER_FAMILY = 12  # stop trying a family after this many slots had no passing version
PEER = ha.PEER  # the alias of the inner copy of a table in a correlated subquery
GAP_DAYS = (30, 90, 180, 365, 730)  # the day cutoffs a date-gap question names
ORDINALS = {2: "second", 3: "third"}
ROOT = Path(__file__).resolve().parent.parent.parent
PRIOR_ROUNDS = (
    ROOT / "data" / "instances" / "questions.jsonl",
    ROOT / "archive" / "data" / "rounds" / "round_1" / "candidates.jsonl",
    ROOT / "archive" / "data" / "rounds" / "round_1" / "probe_dev.jsonl",
)


# ---------------------------------------------------------------- small helpers


def _key(c: HardCand) -> str:
    return qs._shape_key(c.sql)


# "whose defect rate (%) is above 5" reads badly; "whose defect rate is above 5%" says the same thing. Anywhere
# else the "(%)" tag goes: "the second highest gross return" needs no unit (round 1's review flagged the tag).
_PCT_UNIT = re.compile(r" \(%\) ((?:is |are )?(?:above|over|greater than|below|under|less than)) (-?\d(?:[\d,.]*\d)?)")


def tidy(question: str) -> str:
    """Round 1's wording fixes ('1 hour', not '1 hours'), and the percent unit tag moved or dropped."""
    return ha.tidy(_PCT_UNIT.sub(r" \1 \2%", question).replace(" (%)", ""))


def _pct_words(fraction: bool) -> tuple[str, str]:
    """What a share question asks for, and how to give it."""
    if fraction:
        return "fraction", "Give it as an unrounded number between 0 and 1."
    return "percentage", "Give it from 0 to 100, unrounded."


# ---------------------------------------------------------------- 1. the average of counts


def _avg_of_counts(d: _Design, rng: random.Random) -> list[HardCand]:
    """'On average, how many orders does a store have, counting stores with none as 0?'

    The gold counts children per parent through a LEFT JOIN and averages over every parent. The planted mistakes
    average only the parents that have children, count the LEFT JOIN's empty row as 1, or divide 2 integers.
    """
    out = []
    for link in _links(d):
        c, p = link.child, link.parent
        C, Pt, Fk = q(c.name), q(p.name), q(link.fk)
        PK, CK = f"{Pt}.{q(p.pk)}", f"{C}.{q(c.pk)}"
        left = f"FROM {Pt} LEFT JOIN {C} ON {link.on}"

        question = _pick(
            rng,
            [
                f"On average, how many {c.plural} does each {p.sing} have? Count any {p.sing} with no {c.plural} as 0.",
                f"What is the average number of {c.plural} per {p.sing}, counting {p.plural} that have none as 0?",
            ],
        )
        out.append(
            HardCand(
                "group_by",
                "r9_avg_of_counts",
                c.name,
                f"SELECT AVG(n) FROM (SELECT COUNT({CK}) AS n {left} GROUP BY {PK})",
                question,
                [],
                joins=1,
                grouped=True,
                nested=True,
                mistakes=(
                    f"SELECT AVG(n) FROM (SELECT COUNT(*) AS n FROM {C} GROUP BY {C}.{Fk})",  # only parents with any
                    f"SELECT AVG(n) FROM (SELECT COUNT(*) AS n {left} GROUP BY {PK})",  # the empty row counts 1
                    f"SELECT (SELECT COUNT(*) FROM {C}) / (SELECT COUNT(*) FROM {Pt})",  # integer division
                ),
            )
        )

        cconds = _conds(c, rng, qualify=True)
        if cconds:
            cc = rng.choice(cconds)
            on = f"{left} AND {cc.sql}"
            question = _pick(
                rng,
                [
                    f"On average, how many {c.plural} {cc.whose} does each {p.sing} have? Count any {p.sing} with "
                    f"none as 0.",
                    f"What is the average number of {c.plural} {cc.whose} per {p.sing}, counting {p.plural} that "
                    f"have none as 0?",
                ],
            )
            out.append(
                HardCand(
                    "group_by",
                    "r9_avg_of_counts",
                    c.name,
                    f"SELECT AVG(n) FROM (SELECT COUNT({CK}) AS n {on} GROUP BY {PK})",
                    question,
                    [*cc.columns],
                    joins=1,
                    grouped=True,
                    nested=True,
                    conditions=(cc.sql,),
                    mistakes=(
                        # the condition in WHERE turns the LEFT JOIN into an inner one: parents with none drop out
                        f"SELECT AVG(n) FROM (SELECT COUNT({CK}) AS n {left} WHERE {cc.sql} GROUP BY {PK})",
                        f"SELECT AVG(n) FROM (SELECT COUNT(*) AS n {on} GROUP BY {PK})",
                    ),
                )
            )

        for cat in p.role("category"):
            ref, pq = _qual(p, cat["name"]), p.qual(cat)
            question = _pick(
                rng,
                [
                    f"For each {pq}, what is the average number of {c.plural} per {p.sing}? Count any {p.sing} "
                    f"with no {c.plural} as 0.",
                    f"Grouping {p.plural} by {pq}, how many {c.plural} does {_a(p.sing)} have on average in each "
                    f"group, counting {p.plural} with none as 0?",
                ],
            )
            inner = f"SELECT {ref} AS grp, COUNT({CK}) AS n {left} GROUP BY {PK}"
            out.append(
                HardCand(
                    "group_by",
                    "r9_avg_of_counts",
                    c.name,
                    f"SELECT grp, AVG(n) FROM ({inner}) GROUP BY grp",
                    question,
                    [(p.name, cat["name"])],
                    joins=1,
                    grouped=True,
                    nested=True,
                    mistakes=(
                        f"SELECT grp, AVG(n) FROM (SELECT {ref} AS grp, COUNT(*) AS n FROM {C} JOIN {Pt} ON "
                        f"{link.on} GROUP BY {C}.{Fk}) GROUP BY grp",  # only parents with any
                        f"SELECT {ref}, COUNT(*) FROM {C} JOIN {Pt} ON {link.on} GROUP BY {ref}",  # a total
                    ),
                )
            )
            break  # one grouped version per link, so a parent with many categories does not crowd the family
    return out


# ---------------------------------------------------------------- 2. shares


def _share(d: _Design, rng: random.Random) -> list[HardCand]:
    """'What percentage of stores are open?', overall, in each group, or of parents with a matching child.

    The gold multiplies by 100.0 (or 1.0) before it divides, so integer division is a planted mistake, and the
    other scale (a fraction for a percentage) is another.
    """
    out = []
    for t in d.tables:
        T, P = q(t.name), t.plural
        conds = _conds(t, rng)
        if not conds:
            continue
        cond = rng.choice(conds)
        fraction = rng.random() < 0.35
        what, how = _pct_words(fraction)
        scale, other = ("1.0", "100.0") if fraction else ("100.0", "1.0")
        total = f"(SELECT COUNT(*) FROM {T})"
        where = f"FROM {T} WHERE {cond.sql}"
        question = _pick(
            rng,
            [
                f"What {what} of {P} have {cond.has}? {how}",
                f"Out of all {P}, what {what} have {cond.has}? {how}",
            ],
        )
        out.append(
            HardCand(
                "aggregate",
                "r9_share",
                t.name,
                f"SELECT {scale} * COUNT(*) / {total} {where}",
                question,
                [*cond.columns],
                nested=True,
                conditions=(cond.sql,),
                mistakes=(
                    f"SELECT {'' if fraction else '100 * '}COUNT(*) / {total} {where}",  # integer division
                    f"SELECT {other} * COUNT(*) / {total} {where}",  # the other scale
                ),
            )
        )

        for cat in t.role("category"):
            others = [x for x in conds if x.columns[0][1] != cat["name"]]
            if not others:
                continue
            cond = rng.choice(others)
            C, cw = q(cat["name"]), cat_words(cat["name"])
            fraction = rng.random() < 0.35
            what, how = _pct_words(fraction)
            scale = "1.0" if fraction else "100.0"
            hits = f"SUM(CASE WHEN {cond.sql} THEN 1 ELSE 0 END)"
            question = _pick(
                rng,
                [
                    f"For each {cw}, what {what} of the {P} with that {cw} have {cond.has}? Give the {cw} and the "
                    f"{what}, unrounded{', between 0 and 1' if fraction else ', from 0 to 100'}.",
                    f"Within each {cw}, what {what} of {P} have {cond.has}? List every {cw} with its {what}, "
                    f"unrounded{', between 0 and 1' if fraction else ', from 0 to 100'}.",
                ],
            )
            out.append(
                HardCand(
                    "group_by",
                    "r9_share",
                    t.name,
                    f"SELECT {C}, {scale} * {hits} / COUNT(*) FROM {T} GROUP BY {C}",
                    question,
                    [(t.name, cat["name"]), *cond.columns],
                    grouped=True,
                    mistakes=(
                        # a share of every row, not of the group's rows; groups with none drop out
                        f"SELECT {C}, {scale} * COUNT(*) / (SELECT COUNT(*) FROM {T}) FROM {T} WHERE {cond.sql} "
                        f"GROUP BY {C}",
                        f"SELECT {C}, {'' if fraction else '100 * '}{hits} / COUNT(*) FROM {T} GROUP BY {C}",
                    ),
                )
            )
            break  # one grouped version per table

    for link in _links(d):
        c, p = link.child, link.parent
        cconds = _conds(c, rng, qualify=True)
        if not cconds:
            continue
        C, Pt, Fk = q(c.name), q(p.name), q(link.fk)
        cc = rng.choice(cconds)
        fraction = rng.random() < 0.35
        what, how = _pct_words(fraction)
        scale = "1.0" if fraction else "100.0"
        sub = f"EXISTS (SELECT 1 FROM {C} WHERE {C}.{Fk} = {Pt}.{q(p.pk)} AND {cc.sql})"
        total = f"(SELECT COUNT(*) FROM {Pt})"
        question = _pick(
            rng,
            [
                f"What {what} of {p.plural} have at least one {c.sing} {cc.whose}? {how}",
                f"Out of all {p.plural}, what {what} have {_a(c.sing)} {cc.whose}? Count each {p.sing} once. {how}",
            ],
        )
        out.append(
            HardCand(
                "subquery",
                "r9_share",
                p.name,
                f"SELECT {scale} * COUNT(*) / {total} FROM {Pt} WHERE {sub}",
                question,
                [*cc.columns],
                nested=True,
                conditions=(sub, cc.sql),
                mistakes=(
                    # a JOIN counts a parent once per matching child
                    f"SELECT {scale} * COUNT(*) / {total} FROM {Pt} JOIN {C} ON {link.on} WHERE {cc.sql}",
                    f"SELECT {'' if fraction else '100 * '}COUNT(*) / {total} FROM {Pt} WHERE {sub}",
                    f"SELECT {scale} * COUNT(*) / (SELECT COUNT(*) FROM {C}) FROM {C} WHERE {cc.sql}",  # of children
                ),
            )
        )
    return out


# ---------------------------------------------------------------- 3. by year and by month


def _by_period(d: _Design, rng: random.Random) -> list[HardCand]:
    """'How many orders have an order date in each year?' and the same by month inside a window of whole years.

    The gold groups by strftime('%Y') or strftime('%Y-%m'). The answer reports the year or month as text, so the
    question says so ('4-digit text such as '2021''), since the checker never treats '2021' and 2021 as equal.
    The planted mistakes group by the full date or by the wrong period.
    """
    out = []
    for t in d.tables:
        T, P = q(t.name), t.plural
        nums = [n for n in t.role("number") if ha._aggs(n)]
        for dc in t.role("date"):
            D, dw = q(dc["name"]), date_words(dc["name"])
            col = [(t.name, dc["name"])]
            years = qs._full_years(dc)
            if not years:
                continue
            Y, M = f"strftime('%Y', {D})", f"strftime('%Y-%m', {D})"
            ex = rng.choice(years)
            give = f"Give each year as 4-digit text, such as '{ex}'"

            cconds = _conds(t, rng)
            if cconds and rng.random() < 0.5:
                cc = rng.choice(cconds)
                where, conds, cols = f" WHERE {cc.sql}", (cc.sql,), [*col, *cc.columns]
                subject = f"{P} {cc.whose}"
            else:
                where, conds, cols, subject = "", (), col, P
            question = _pick(
                rng,
                [
                    f"How many {subject} are there in each year of their {dw}? {give}, with its count, and leave "
                    f"out any year with none.",
                    f"For each year, count the {subject} {'and ' if conds else ''}whose {dw} {_is(dw)} in that year. "
                    f"{give}, with its count, leaving out any year with none.",
                ],
            )
            out.append(
                HardCand(
                    "date_range",
                    "r9_by_year",
                    t.name,
                    f"SELECT {Y}, COUNT(*) FROM {T}{where} GROUP BY {Y}",
                    question,
                    cols,
                    grouped=True,
                    conditions=conds,
                    mistakes=(
                        f"SELECT {D}, COUNT(*) FROM {T}{where} GROUP BY {D}",  # the full date
                        f"SELECT {M}, COUNT(*) FROM {T}{where} GROUP BY {M}",  # by month
                    ),
                )
            )

            if nums:
                n = rng.choice(nums)
                agg = rng.choice(ha._aggs(n))
                aw, expr = _agg_phrase(agg, n, rng), f"{agg}({q(n['name'])})"
                question = _pick(
                    rng,
                    [
                        f"What is the {aw} of {P} in each year of their {dw}? {give}, with the {aw}.",
                        f"Grouping {P} by the year of their {dw}, what is the {aw} in each year? {give}.",
                    ],
                )
                out.append(
                    HardCand(
                        "date_range",
                        "r9_by_year",
                        t.name,
                        f"SELECT {Y}, {expr} FROM {T} GROUP BY {Y}",
                        question,
                        [(t.name, n["name"]), *col],
                        grouped=True,
                        mistakes=(
                            f"SELECT {D}, {expr} FROM {T} GROUP BY {D}",
                            f"SELECT {M}, {expr} FROM {T} GROUP BY {M}",
                        ),
                    )
                )

            # By month, inside 1 or 2 whole years: January 1 of the first through December 31 of the last.
            length = rng.choice((1, 2)) if len(years) >= 2 else 1
            first = rng.choice(years[: len(years) - length + 1])
            last = first + length - 1
            a, b = f"{first}-01-01", f"{last}-12-01" if "month" in dc["name"] else f"{last}-12-31"
            window = f"{D} BETWEEN '{a}' AND '{b}'"
            span = f"From {fmt_date(a)} through {fmt_date(b)}"
            give = f"Give each month as 'YYYY-MM' text, such as '{first}-03'"
            mistake_m = f"strftime('%m', {D})"  # the month of the year, every year together
            question = _pick(
                rng,
                [
                    f"{span}, how many {P} have {_some(dw)} in each month? {give}, with its count, and leave out "
                    f"any month with none.",
                    f"Count the {P} by the month of their {dw}, for {plural_words(dw)} from {fmt_date(a)} through "
                    f"{fmt_date(b)}. "
                    f"{give}, leaving out any month with none.",
                ],
            )
            out.append(
                HardCand(
                    "date_range",
                    "r9_by_month",
                    t.name,
                    f"SELECT {M}, COUNT(*) FROM {T} WHERE {window} GROUP BY {M}",
                    question,
                    col,
                    grouped=True,
                    conditions=(window,),
                    mistakes=(
                        f"SELECT {D}, COUNT(*) FROM {T} WHERE {window} GROUP BY {D}",
                        f"SELECT {mistake_m}, COUNT(*) FROM {T} WHERE {window} GROUP BY {mistake_m}",
                        f"SELECT {Y}, COUNT(*) FROM {T} WHERE {window} GROUP BY {Y}",
                    ),
                )
            )
            if nums:
                n = rng.choice(nums)
                agg = rng.choice(ha._aggs(n))
                aw, expr = _agg_phrase(agg, n, rng), f"{agg}({q(n['name'])})"
                question = _pick(
                    rng,
                    [
                        f"{span}, what is the {aw} of {P} in each month of their {dw}? {give}, with the {aw}, "
                        f"leaving out any month with none.",
                        f"For {P} whose {dw} {_is(dw)} from {fmt_date(a)} through {fmt_date(b)}, what is the {aw} "
                        f"in each month of their {dw}? {give}, leaving out any month with none.",
                    ],
                )
                out.append(
                    HardCand(
                        "date_range",
                        "r9_by_month",
                        t.name,
                        f"SELECT {M}, {expr} FROM {T} WHERE {window} GROUP BY {M}",
                        question,
                        [(t.name, n["name"]), *col],
                        grouped=True,
                        conditions=(window,),
                        mistakes=(
                            f"SELECT {D}, {expr} FROM {T} WHERE {window} GROUP BY {D}",
                            f"SELECT {mistake_m}, {expr} FROM {T} WHERE {window} GROUP BY {mistake_m}",
                        ),
                    )
                )
    return out


# ---------------------------------------------------------------- 4. days between 2 dates


def _date_pairs(t: qs._Table) -> list[tuple[dict, dict]]:
    """Pairs of date columns of one table, the one whose range starts earlier first: (start date, end date)."""
    dates = sorted(t.role("date"), key=lambda c: (c["min"], c["max"], c["name"]))
    return [(a, b) for i, a in enumerate(dates) for b in dates[i + 1 :]]


def _days_between(d: _Design, rng: random.Random) -> list[HardCand]:
    """'How many projects have a completion date more than 365 days after their start date?' and the average gap.

    The gold subtracts julianday values. The planted mistakes subtract the date strings (SQLite reads only the
    leading year, so the gap comes out in years), reverse the 2 dates, or take the gap's absolute value. The 2
    columns are filled independently, so a row's later date can come first; every question says which way it
    counts, and that is what makes the absolute value wrong.
    """
    out = []
    for t in d.tables:
        T, P = q(t.name), t.plural
        for a, b in _date_pairs(t):
            A, B, aw, bw = q(a["name"]), q(b["name"]), date_words(a["name"]), date_words(b["name"])
            if aw == bw:
                continue
            gap, back = f"julianday({B}) - julianday({A})", f"julianday({A}) - julianday({B})"
            can_be_negative = a["max"] > b["min"]
            cols = [(t.name, a["name"]), (t.name, b["name"])]
            n_days = rng.choice(GAP_DAYS)
            where = f"{gap} > {n_days}"
            question = _pick(
                rng,
                [
                    f"How many {P} have {_a(bw)} more than {n_days} days after their {aw}?",
                    f"Count the {P} whose {bw} falls more than {n_days} days after their {aw}.",
                ],
            )
            mistakes = [
                f"SELECT COUNT(*) FROM {T} WHERE {B} - {A} > {n_days}",  # date strings subtracted
                f"SELECT COUNT(*) FROM {T} WHERE {back} > {n_days}",  # the 2 dates reversed
            ]
            if can_be_negative:
                mistakes.append(f"SELECT COUNT(*) FROM {T} WHERE ABS({gap}) > {n_days}")
            out.append(
                HardCand(
                    "date_range",
                    "r9_days_between",
                    t.name,
                    f"SELECT COUNT(*) FROM {T} WHERE {where}",
                    question,
                    cols,
                    conditions=(where,),
                    mistakes=tuple(mistakes),
                )
            )

            if t.name_cols:
                n_days = rng.choice(GAP_DAYS)
                where = f"{gap} > {n_days}"
                names = _names_sql(t)
                question = _pick(
                    rng,
                    [
                        f"Which {P} have {_a(bw)} more than {n_days} days after their {aw}? Give their {t.name_words}.",
                        f"List the {t.name_words} of the {P} whose {bw} falls more than {n_days} days after their "
                        f"{aw}.",
                    ],
                )
                mistakes = [
                    f"SELECT {names} FROM {T} WHERE {B} - {A} > {n_days}",
                    f"SELECT {names} FROM {T} WHERE {back} > {n_days}",
                ]
                if can_be_negative:
                    mistakes.append(f"SELECT {names} FROM {T} WHERE ABS({gap}) > {n_days}")
                out.append(
                    HardCand(
                        "date_range",
                        "r9_days_between",
                        t.name,
                        f"SELECT {names} FROM {T} WHERE {where}",
                        question,
                        [*_name_columns(t), *cols],
                        unique_names=(t.name,),
                        conditions=(where,),
                        mistakes=tuple(mistakes),
                    )
                )

            negative = (
                f" {article(bw).title()} {bw} before the {aw} counts as a negative number of days."
                if can_be_negative
                else ""
            )
            question = _pick(
                rng,
                [
                    f"Across all {P}, what is the average number of days from the {aw} to the {bw}?{negative}",
                    f"On average, how many days does {_a(t.sing)}'s {bw} fall after the {aw}?{negative}",
                ],
            )
            mistakes = [f"SELECT AVG({B} - {A}) FROM {T}", f"SELECT AVG({back}) FROM {T}"]
            if can_be_negative:
                mistakes.append(f"SELECT AVG(ABS({gap})) FROM {T}")
            out.append(
                HardCand(
                    "date_range",
                    "r9_days_between",
                    t.name,
                    f"SELECT AVG({gap}) FROM {T}",
                    question,
                    cols,
                    mistakes=tuple(mistakes),
                )
            )

            cats = t.role("category")
            if cats:
                cat = rng.choice(cats)
                C, cw = q(cat["name"]), cat_words(cat["name"])
                question = _pick(
                    rng,
                    [
                        f"For each {cw}, what is the average number of days from the {aw} to the {bw} of the {P} "
                        f"with that {cw}?{negative}",
                        f"Grouping {P} by {cw}, how many days after the {aw} does the {bw} fall on average in each "
                        f"group?{negative}",
                    ],
                )
                mistakes = [
                    f"SELECT {C}, AVG({B} - {A}) FROM {T} GROUP BY {C}",
                    f"SELECT {C}, AVG({back}) FROM {T} GROUP BY {C}",
                ]
                if can_be_negative:
                    mistakes.append(f"SELECT {C}, AVG(ABS({gap})) FROM {T} GROUP BY {C}")
                out.append(
                    HardCand(
                        "date_range",
                        "r9_days_between",
                        t.name,
                        f"SELECT {C}, AVG({gap}) FROM {T} GROUP BY {C}",
                        question,
                        [(t.name, cat["name"]), *cols],
                        grouped=True,
                        mistakes=tuple(mistakes),
                    )
                )
    return out


# ---------------------------------------------------------------- 5. both and neither


def _cat_value(t: qs._Table, col: dict, value: str) -> qs._Cond:
    """Round 0's category condition (questions._cat_cond) for a value I pick, qualified with its table."""
    w = cat_words(col["name"])
    return qs._Cond(
        f"{_qual(t, col['name'])} = {qs.sql_str(value)}",
        f"{_some(w)} of {qs._say(value)}",
        f"whose {w} {_is(w)} {qs._say(value)}",
        ((t.name, col["name"]),),
    )


def _two_conds(c: qs._Table, rng: random.Random) -> tuple[qs._Cond, qs._Cond] | None:
    """2 conditions on one child table: on 2 different columns, or 2 values of one category column."""
    conds = _conds(c, rng, qualify=True)
    if len(conds) >= 2 and rng.random() < 0.6:
        x, y = rng.sample(conds, 2)
        return x, y
    cats = [col for col in c.role("category") if len(col["values"]) >= 2]
    if cats:
        cat = rng.choice(cats)
        return tuple(_cat_value(c, cat, v) for v in rng.sample(cat["values"], 2))
    if len(conds) >= 2:
        x, y = rng.sample(conds, 2)
        return x, y
    return None


def _both_neither(d: _Design, rng: random.Random) -> list[HardCand]:
    """'Which stores have both a late order and an order above 100?' and 'Which stores have neither?'.

    Both conditions are checked with their own EXISTS, so 2 different children may meet them. The planted
    mistakes ask one child to meet both, or join the 2 with OR.
    """
    out = []
    for link in _links(d):
        c, p = link.child, link.parent
        if not p.name_cols:
            continue
        C, Pt, Fk = q(c.name), q(p.name), q(link.fk)
        names, nw = _names_sql(p, True), p.name_words
        corr = f"{C}.{Fk} = {Pt}.{q(p.pk)}"

        def sub(*conds: str, corr=corr, C=C) -> str:
            return f"EXISTS (SELECT 1 FROM {C} WHERE {corr} AND {' AND '.join(conds)})"

        pair = _two_conds(c, rng)
        if pair:
            x, y = pair
            same_column = x.columns == y.columns
            sx, sy = sub(x.sql), sub(y.sql)
            if same_column:
                options = [
                    f"Which {p.plural} have both {_a(c.sing)} {x.whose} and another {c.sing} {y.whose}? Give "
                    f"their {nw}.",
                    f"List the {nw} of the {p.plural} that have at least one {c.sing} {x.whose} and at least one "
                    f"{c.sing} {y.whose}.",
                ]
            else:
                options = [
                    f"Which {p.plural} have both {_a(c.sing)} {x.whose} and {_a(c.sing)} {y.whose}? One {c.sing} "
                    f"may meet both, or 2 different ones may. Give their {nw}.",
                    f"List the {nw} of the {p.plural} that have at least one {c.sing} {x.whose} and also at least "
                    f"one {c.sing} {y.whose}, whether or not it is the same {c.sing}.",
                ]
            out.append(
                HardCand(
                    "subquery",
                    "r9_both",
                    p.name,
                    f"SELECT {names} FROM {Pt} WHERE {sx} AND {sy}",
                    _pick(rng, options),
                    [*_name_columns(p), *x.columns, *y.columns],
                    nested=True,
                    unique_names=(p.name,),
                    conditions=(sx, sy, x.sql, y.sql),
                    mistakes=(
                        f"SELECT {names} FROM {Pt} WHERE {sub(x.sql, y.sql)}",  # one child meets both
                        f"SELECT {names} FROM {Pt} WHERE {sx} OR {sy}",
                    ),
                )
            )

        pair = _two_conds(c, rng)
        if pair:
            x, y = pair
            sx, sy = sub(x.sql), sub(y.sql)
            options = [
                f"Which {p.plural} have no {c.sing} {x.whose} and no {c.sing} {y.whose}? Give their {nw}, "
                f"including any {p.sing} with no {c.plural} at all.",
                f"List the {nw} of the {p.plural} with neither {_a(c.sing)} {x.whose} nor {_a(c.sing)} {y.whose}, "
                f"including any {p.sing} with no {c.plural} at all.",
            ]
            out.append(
                HardCand(
                    "subquery",
                    "r9_neither",
                    p.name,
                    f"SELECT {names} FROM {Pt} WHERE NOT {sx} AND NOT {sy}",
                    _pick(rng, options),
                    [*_name_columns(p), *x.columns, *y.columns],
                    nested=True,
                    unique_names=(p.name,),
                    conditions=(f"NOT {sx}", f"NOT {sy}", x.sql, y.sql),
                    mistakes=(
                        f"SELECT {names} FROM {Pt} WHERE NOT {sub(x.sql, y.sql)}",  # no child meeting both
                        f"SELECT {names} FROM {Pt} WHERE NOT {sx} OR NOT {sy}",
                        # some child meets neither, and parents with no children drop out
                        f"SELECT DISTINCT {names} FROM {Pt} JOIN {C} ON {link.on} WHERE NOT ({x.sql}) AND "
                        f"NOT ({y.sql})",
                    ),
                )
            )
    return out


# ---------------------------------------------------------------- 6. above the group's own average


def _above_group_avg(d: _Design, rng: random.Random) -> list[HardCand]:
    """'Which stores have a revenue above the average for their city?': a correlated subquery, not the overall
    average, which is the planted mistake."""
    out = []
    for t in d.tables:
        T, P = q(t.name), t.plural
        nums = [n for n in t.role("number") if not ha._averaged(n)]
        cats = t.role("category")
        if not nums or not cats:
            continue
        for cat in cats:
            n, above = rng.choice(nums), rng.random() < 0.7
            C, N, cw, nw = q(cat["name"]), q(n["name"]), cat_words(cat["name"]), num_words(n["name"])
            op, side = (">" if above else "<"), _side(n, above)
            vs = _have_vs(n, above, side)
            own = f"(SELECT AVG({PEER}.{N}) FROM {T} AS {PEER} WHERE {PEER}.{C} = {T}.{C})"
            overall = f"(SELECT AVG({N}) FROM {T})"
            cond = f"{T}.{N} {op} {own}"
            cols = [(t.name, cat["name"]), (t.name, n["name"])]
            if t.name_cols and rng.random() < 0.6:
                names = _names_sql(t, True)
                question = _pick(
                    rng,
                    [
                        f"Which {P} have {vs} the {_the_avg(n)} of the {P} with the same {cw}? Give their "
                        f"{t.name_words}.",
                        f"List the {t.name_words} of the {P} whose {nw} {_is(nw)} {side} the average for their {cw}.",
                    ],
                )
                out.append(
                    HardCand(
                        "subquery",
                        "r9_above_group_avg",
                        t.name,
                        f"SELECT {names} FROM {T} WHERE {cond}",
                        question,
                        [*_name_columns(t), *cols],
                        nested=True,
                        unique_names=(t.name,),
                        conditions=(cond,),
                        mistakes=(f"SELECT {names} FROM {T} WHERE {T}.{N} {op} {overall}",),
                    )
                )
            else:
                question = _pick(
                    rng,
                    [
                        f"How many {P} have {vs} the {_the_avg(n)} of the {P} with the same {cw}?",
                        f"Count the {P} whose {nw} {_is(nw)} {side} the average for their {cw}.",
                    ],
                )
                out.append(
                    HardCand(
                        "subquery",
                        "r9_above_group_avg",
                        t.name,
                        f"SELECT COUNT(*) FROM {T} WHERE {cond}",
                        question,
                        cols,
                        nested=True,
                        conditions=(cond,),
                        mistakes=(f"SELECT COUNT(*) FROM {T} WHERE {T}.{N} {op} {overall}",),
                    )
                )

    for link in _links(d):
        c, p = link.child, link.parent
        nums = [n for n in c.role("number") if not ha._averaged(n)]
        if not nums:
            continue
        C, Fk = q(c.name), q(link.fk)
        n, above = rng.choice(nums), rng.random() < 0.7
        N, nw = q(n["name"]), num_words(n["name"])
        op, side = (">" if above else "<"), _side(n, above)
        vs = _have_vs(n, above, side)
        own = f"(SELECT AVG({PEER}.{N}) FROM {C} AS {PEER} WHERE {PEER}.{Fk} = {C}.{Fk})"
        overall = f"(SELECT AVG({N}) FROM {C})"
        cond = f"{C}.{N} {op} {own}"
        cols = [(c.name, n["name"])]
        if c.name_cols and rng.random() < 0.6:
            names = _names_sql(c, True)
            question = _pick(
                rng,
                [
                    f"Which {c.plural} have {vs} the {_the_avg(n)} of all {c.plural} of the same {p.sing}? Give "
                    f"their {c.name_words}.",
                    f"List the {c.name_words} of the {c.plural} whose {nw} {_is(nw)} {side} the average across "
                    f"their {p.sing}'s {c.plural}.",
                ],
            )
            out.append(
                HardCand(
                    "subquery",
                    "r9_above_group_avg",
                    c.name,
                    f"SELECT {names} FROM {C} WHERE {cond}",
                    question,
                    [*_name_columns(c), *cols],
                    nested=True,
                    unique_names=(c.name,),
                    conditions=(cond,),
                    mistakes=(f"SELECT {names} FROM {C} WHERE {C}.{N} {op} {overall}",),
                )
            )
        else:
            question = _pick(
                rng,
                [
                    f"How many {c.plural} have {vs} the {_the_avg(n)} of all {c.plural} of the same {p.sing}?",
                    f"Count the {c.plural} whose {nw} {_is(nw)} {side} the average across their {p.sing}'s {c.plural}.",
                ],
            )
            out.append(
                HardCand(
                    "subquery",
                    "r9_above_group_avg",
                    c.name,
                    f"SELECT COUNT(*) FROM {C} WHERE {cond}",
                    question,
                    cols,
                    nested=True,
                    conditions=(cond,),
                    mistakes=(f"SELECT COUNT(*) FROM {C} WHERE {C}.{N} {op} {overall}",),
                )
            )
    return out


# ---------------------------------------------------------------- 7. the 2nd or 3rd highest


def _rank_expr(table: str, key: str, n: str, desc: bool) -> str:
    """How many rows of the same group beat this row: 0 for the top row, 1 for the 2nd."""
    beats = ">" if desc else "<"
    same = f"{PEER}.{key} = {table}.{key}"
    return f"(SELECT COUNT(*) FROM {table} AS {PEER} WHERE {same} AND {PEER}.{n} {beats} {table}.{n})"


def _rank_ties(table: str, key: str, rank: str) -> str:
    """One value per (group, rank) for the top 2 ranks: a repeat means a tie for the top or for 2nd place."""
    return f"SELECT {table}.{key} || '|' || {rank} FROM {table} WHERE {rank} <= 1"


def _nth_highest(d: _Design, rng: random.Random) -> list[HardCand]:
    """'Which store has the third highest revenue?' overall, and 'the second highest in each city'.

    I keep a question only when no tie touches the ranks it names (tie_sql), so "second highest" has one
    reading: the 2nd row and the row with the 2nd distinct value are the same row. The planted mistakes are an
    OFFSET off by one, the wrong direction, the top row of each group, and the overall 2nd for a per-group ask.
    """
    out = []
    for t in d.tables:
        nums = [n for n in t.role("number") if _rankable(n)]
        if not t.name_cols or not nums:
            continue
        T, names = q(t.name), _names_sql(t, True)
        n, desc, k = rng.choice(nums), rng.random() < 0.7, rng.choice((2, 3))
        N = q(n["name"])
        direction, back = ("DESC", "ASC") if desc else ("ASC", "DESC")
        best = _most(n, desc, _top_words(desc, rng))
        question = _pick(
            rng,
            [
                f"Which {t.sing} has the {ORDINALS[k]} {best}? Give {t.poss} {t.name_word}.",
                f"What is the {t.name_word} of the {t.sing} with the {ORDINALS[k]} {best}?",
            ],
        )
        order = f"FROM {T} ORDER BY {T}.{N}"
        out.append(
            HardCand(
                "order_limit",
                "r9_nth_highest",
                t.name,
                f"SELECT {names} {order} {direction} LIMIT 1 OFFSET {k - 1}",
                question,
                [*_name_columns(t), (t.name, n["name"])],
                limit=1,
                tie_sql=f"SELECT {T}.{N} {order} {direction} LIMIT {k + 1}",
                unique_names=(t.name,),
                mistakes=(
                    f"SELECT {names} {order} {direction} LIMIT 1 OFFSET {k}",  # one place too far
                    f"SELECT {names} {order} {direction} LIMIT 1 OFFSET {k - 2}",  # one place too near
                    f"SELECT {names} {order} {back} LIMIT 1 OFFSET {k - 1}",
                ),
            )
        )

        for cat in t.role("category"):
            n, desc = rng.choice(nums), rng.random() < 0.7
            N, C, cw = q(n["name"]), q(cat["name"]), cat_words(cat["name"])
            direction = "DESC" if desc else "ASC"
            best = _most(n, desc, _top_words(desc, rng))
            rank = _rank_expr(T, C, N, desc)
            question = _pick(
                rng,
                [
                    f"For each {cw}, which {t.sing} has the second {best}? Give the {cw} and {_poss_of(t)} "
                    f"{t.name_word}, leaving out any {cw} with only 1 {t.sing}.",
                    f"In every {cw} with at least 2 {t.plural}, find the {t.sing} with the second {best}. Give the "
                    f"{cw} and {_poss_of(t)} {t.name_word}.",
                ],
            )
            out.append(
                HardCand(
                    "order_limit",
                    "r9_nth_highest",
                    t.name,
                    f"SELECT {T}.{C}, {names} FROM {T} WHERE {rank} = 1",
                    question,
                    [(t.name, cat["name"]), *_name_columns(t), (t.name, n["name"])],
                    nested=True,
                    tie_sql=_rank_ties(T, C, rank),
                    unique_names=(t.name,),
                    conditions=(f"{rank} = 1",),
                    mistakes=(
                        f"SELECT {T}.{C}, {names} FROM {T} WHERE {rank} = 0",  # the top of each group
                        f"SELECT {T}.{C}, {names} FROM {T} WHERE {rank} = 2",  # the 3rd
                        f"SELECT {T}.{C}, {names} FROM {T} ORDER BY {T}.{N} {direction} LIMIT 1 OFFSET 1",
                    ),
                )
            )
            break  # one per table; the parent version below adds more

    for link in _links(d):
        c, p = link.child, link.parent
        nums = [n for n in c.role("number") if _rankable(n)]
        if not c.name_cols or not p.name_cols or not nums:
            continue
        C, Pt, Fk = q(c.name), q(p.name), q(link.fk)
        n, desc = rng.choice(nums), rng.random() < 0.7
        N = q(n["name"])
        direction = "DESC" if desc else "ASC"
        best = _most(n, desc, _top_words(desc, rng))
        rank = _rank_expr(C, Fk, N, desc)
        pnames, cnames = _names_sql(p, True), _names_sql(c, True)
        base = f"FROM {C} JOIN {Pt} ON {link.on}"
        question = _pick(
            rng,
            [
                f"For each {p.sing}, which of {p.poss} {c.plural} has the second {best}? Give {_poss_of(p)} "
                f"{p.name_word} and {_poss_of(c)} {c.name_word}, leaving out any {p.sing} with fewer than 2 "
                f"{c.plural}.",
                f"Which {c.sing} has the second {best} under each {p.sing}? List each {p.sing}'s {p.name_word} "
                f"with that {c.sing}'s {c.name_word}, leaving out any {p.sing} with fewer than 2 {c.plural}.",
            ],
        )
        out.append(
            HardCand(
                "order_limit",
                "r9_nth_highest",
                c.name,
                f"SELECT {pnames}, {cnames} {base} WHERE {rank} = 1",
                question,
                [*_name_columns(p), *_name_columns(c), (c.name, n["name"])],
                joins=1,
                nested=True,
                tie_sql=_rank_ties(C, Fk, rank),
                unique_names=(p.name, c.name),
                conditions=(f"{rank} = 1",),
                mistakes=(
                    f"SELECT {pnames}, {cnames} {base} WHERE {rank} = 0",
                    f"SELECT {pnames}, {cnames} {base} WHERE {rank} = 2",
                    f"SELECT {pnames}, {cnames} {base} ORDER BY {C}.{N} {direction} LIMIT 1 OFFSET 1",
                ),
            )
        )
    return out


# ---------------------------------------------------------------- 8. count distinct


def _count_distinct(d: _Design, rng: random.Random) -> list[HardCand]:
    """'How many different stores in a dry region have a late order?' and 'how many different climates do the
    stores with a late order have?': COUNT(DISTINCT ...) across a join, where COUNT(*) is the planted mistake."""
    out = []
    for link in _links(d):
        c, p = link.child, link.parent
        cconds = _conds(c, rng, qualify=True)
        if not cconds:
            continue
        C, Pt, Fk = q(c.name), q(p.name), q(link.fk)
        base = f"FROM {C} JOIN {Pt} ON {link.on}"

        pconds = _conds(p, rng, qualify=True)
        if pconds:
            cc, pc = rng.choice(cconds), rng.choice(pconds)
            where = f"WHERE {cc.sql} AND {pc.sql}"
            question = _pick(
                rng,
                [
                    f"How many different {p.plural} {pc.whose} have {_a(c.sing)} {cc.whose}?",
                    f"Among {p.plural} {pc.whose}, how many distinct ones have at least one {c.sing} {cc.whose}?",
                ],
            )
            out.append(
                HardCand(
                    "join",
                    "r9_count_distinct",
                    c.name,
                    f"SELECT COUNT(DISTINCT {C}.{Fk}) {base} {where}",
                    question,
                    [*cc.columns, *pc.columns],
                    joins=1,
                    conditions=(cc.sql, pc.sql),
                    mistakes=(f"SELECT COUNT(*) {base} {where}", f"SELECT COUNT({C}.{Fk}) {base} {where}"),
                )
            )

        for cat in p.role("category"):
            cc = rng.choice(cconds)
            ref, pq = _qual(p, cat["name"]), p.qual(cat)
            question = _pick(
                rng,
                [
                    f"How many different {plural_words(pq)} are there among the {p.plural} that have {_a(c.sing)} "
                    f"{cc.whose}?",
                    f"How many distinct {plural_words(pq)} do the {p.plural} of {c.plural} {cc.whose} have between "
                    f"them?",
                ],
            )
            where = f"WHERE {cc.sql}"
            out.append(
                HardCand(
                    "join",
                    "r9_count_distinct",
                    c.name,
                    f"SELECT COUNT(DISTINCT {ref}) {base} {where}",
                    question,
                    [(p.name, cat["name"]), *cc.columns],
                    joins=1,
                    conditions=(cc.sql,),
                    mistakes=(
                        f"SELECT COUNT(*) {base} {where}",
                        f"SELECT COUNT(DISTINCT {C}.{Fk}) {base} {where}",  # the parents, not their values
                    ),
                )
            )
            break
    return out


# ---------------------------------------------------------------- the entry point

FAMILIES = {
    "r9_avg_of_counts": _avg_of_counts,
    "r9_share": _share,
    "r9_by_period": _by_period,  # writes r9_by_year and r9_by_month
    "r9_days_between": _days_between,
    "r9_both_neither": _both_neither,  # writes r9_both and r9_neither
    "r9_above_group_avg": _above_group_avg,
    "r9_nth_highest": _nth_highest,
    "r9_count_distinct": _count_distinct,
}
# The pools the generator takes turns between: one per template pattern.
POOLS = (
    "r9_avg_of_counts",
    "r9_share",
    "r9_by_year",
    "r9_by_month",
    "r9_days_between",
    "r9_both",
    "r9_neither",
    "r9_above_group_avg",
    "r9_nth_highest",
    "r9_count_distinct",
)


def _slots(d: _Design, schema_id: str, seed: int) -> dict[str, list[list[HardCand]]]:
    """Candidates per pool, each slot holding up to VERSIONS versions of one query with different literals."""
    tables = {t.name: t for t in d.tables}
    slots: dict[str, dict[str, list[HardCand]]] = {pool: {} for pool in POOLS}
    for k in range(VERSIONS):
        rng = random.Random(f"{seed}:{schema_id}:r9_answerable:{k}")
        for builder in FAMILIES.values():
            for c in builder(d, rng):
                c.question = qs._possessive(c, tables)
                c.question = tidy(c.question)
                versions = slots[c.template].setdefault(_key(c), [])
                if all(v.sql != c.sql for v in versions):
                    versions.append(c)
    return {pool: list(by_key.values()) for pool, by_key in slots.items()}


def _spread(slots: list[list[HardCand]], rng: random.Random) -> list[list[HardCand]]:
    """Shuffle, then interleave by table so one table does not crowd out the rest of its pool."""
    rng.shuffle(slots)
    groups: dict[str, list[list[HardCand]]] = {}
    for slot in slots:
        groups.setdefault(slot[0].table + str(slot[0].joins), []).append(slot)
    order = list(groups)
    rng.shuffle(order)
    out = []
    while any(groups.values()):
        for key in order:
            if groups[key]:
                out.append(groups[key].pop(0))
    out = [[c for c in slot if not qs._SUMS_A_LIMIT.search(c.sql)] for slot in out]
    return [slot for slot in out if slot]


def _run(
    schema: dict,
    paths: list[Path],
    seed: int,
    target: int,
    exclude_sql: set[str] | frozenset,
    exclude_questions: set[str] | frozenset,
) -> tuple[list[dict], Counter, dict[str, Counter]]:
    target = min(target, MAX_NUMBER)
    rng = random.Random(f"{seed}:{schema['schema_id']}:r9_answerable")
    d = design(schema)
    tables = {t.name: t for t in d.tables}
    slots = _slots(d, schema["schema_id"], seed)
    pools = {pool: _spread(slots[pool], rng) for pool in POOLS}
    order = list(POOLS)
    rng.shuffle(order)

    kept: list[tuple[HardCand, list[int]]] = []
    seen_sql, seen_question = set(exclude_sql), set(exclude_questions)
    failures, outcomes = Counter(), Counter()
    by_pool: dict[str, Counter] = {pool: Counter() for pool in POOLS}
    unique: dict[str, bool] = {}

    def open_(pool: str) -> bool:
        return bool(pools[pool]) and failures[pool] < MAX_FAILURES_PER_FAMILY

    while len(kept) < target and any(open_(pool) for pool in order):
        for pool in order:
            while len(kept) < target and open_(pool):
                found = None
                for c in pools[pool].pop(0):
                    if c.sql in seen_sql or c.question in seen_question:
                        continue
                    counts, outcome = hc.check(c, paths, tables, unique)
                    outcomes[outcome] += 1
                    by_pool[pool][outcome] += 1
                    if counts is not None:
                        found = (c, counts)
                        break
                if found is None:
                    failures[pool] += 1
                    continue
                seen_sql.add(found[0].sql)
                seen_question.add(found[0].question)
                kept.append(found)
                break

    records = [
        hc.answerable_record(schema, i, c, counts, None, id_prefix=ID_PREFIX, round_=ROUND)
        for i, (c, counts) in enumerate(kept, start=1)
    ]
    return records, outcomes, by_pool


def generate(
    schema: dict,
    paths: list[Path],
    seed: int = 0,
    target: int = DEFAULT_TARGET,
    exclude_sql: set[str] = frozenset(),
    exclude_questions: set[str] = frozenset(),
) -> tuple[list[dict], Counter]:
    """Up to `target` r9 answerable records for one design, and a count of every version tried by outcome.

    I take turns between the pools, so none crowds out the rest; within a pool each slot tries its versions in
    turn through hard_common.check. Anything whose SQL is in `exclude_sql` or whose question is in
    `exclude_questions` is skipped. The same seed always gives the same records. The target is capped at 500, so
    the ids never reach r9_declines.py's, which start at 501.
    """
    records, outcomes, _ = _run(schema, paths, seed, target, exclude_sql, exclude_questions)
    return records, outcomes


def prior_texts(paths: tuple[Path, ...] = PRIOR_ROUNDS) -> tuple[set[str], set[str]]:
    """Every question text and gold query of round 0 and round 1, from the files that exist, to exclude."""
    texts, sqls = set(), set()
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    texts.add(r["question"])
                    if r.get("gold_sql"):
                        sqls.add(r["gold_sql"])
    return texts, sqls


# ---------------------------------------------------------------- grading copies 6 to 20

# The per-group rank condition at the end of a gold query: "(SELECT COUNT(*) FROM <T> AS peer WHERE peer.<K> =
# <T>.<K> AND peer.<N> > <T>.<N>) = 1".
_RANK_IN_GROUP = re.compile(
    rf" WHERE (\(SELECT COUNT\(\*\) FROM (\S+) AS {PEER} WHERE {PEER}\.(\S+) = \S+ AND {PEER}\.\S+ [<>] \S+\)) = 1$"
)
_NTH_OVERALL = re.compile(r" FROM (\S+) ORDER BY (\S+) (DESC|ASC) LIMIT 1 OFFSET (\d+)$")


def extra_copy_ok(record: dict, path: Path) -> bool:
    """False if a tie touches the ranks an r9_nth_highest gold names on this copy, so "the second highest" has 2
    right answers there; True for every other copy and every other template.

    hard_common.check rules such ties out on copies 1 to 5; grading also uses copies 6 to 20 (eval_copies), whose
    own tie check reads only a LIMIT at the very end of the query, never LIMIT 1 OFFSET 1.
    """
    if not record["template"].endswith("/r9_nth_highest"):
        return True
    sql = record["gold_sql"]
    m = _RANK_IN_GROUP.search(sql)
    if m:
        rank, table, key = m.groups()
        tie_sql = _rank_ties(table, key, rank)
    else:
        m = _NTH_OVERALL.search(sql)
        if not m:
            raise ValueError(f"{record['question_id']}: no rank condition in {sql!r}")
        table, col, direction, offset = m.groups()
        tie_sql = f"SELECT {col} FROM {table} ORDER BY {col} {direction} LIMIT {int(offset) + 2}"
    r = qs.run_readonly(path, tie_sql)
    if r.status != "ok":
        return False
    values = [row[0] for row in r.rows]
    return len(values) == len(set(values))


# ---------------------------------------------------------------- summary run


def family(record: dict) -> str:
    """The pool a record came from, read from its template."""
    return record["template"].split("/", 1)[1]


def _one(args: tuple[str, int, int, frozenset, frozenset]) -> tuple[str, list[dict], dict[str, Counter]]:
    folder, seed, target, sqls, texts = args
    schema = json.loads((Path(folder) / "schema.json").read_text(encoding="utf-8"))
    records, _, by_pool = _run(schema, copy_paths(Path(folder)), seed, target, sqls, texts)
    return schema["schema_id"], records, by_pool


def split_folders(root: Path, split: str) -> list[Path]:
    """The design folders whose topic make_splits assigns to `split`, with all 5 copies on disk."""
    index = make_splits.topic_index(make_splits.load_manifest()["splits"])
    out = []
    for f in sorted(root.glob("*/schema.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        if index.get((s["family"], s["topic"])) == split and all(p.exists() for p in copy_paths(f.parent)):
            out.append(f.parent)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the 9B's harder answerable questions; print the yield.")
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT, help="folder holding the designs")
    parser.add_argument("--split", default="train", help="the split whose designs to use")
    parser.add_argument("--designs", type=int, default=40, help="designs to sample, spread evenly; 0 for all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--show", type=int, default=0, help="print this many example records per pool")
    parser.add_argument("--out", type=Path, help="optional JSONL file for the records")
    args = parser.parse_args(argv)

    folders = split_folders(args.root, args.split)
    step = max(1, len(folders) // args.designs) if args.designs else 1
    folders = folders[::step][: args.designs or None]
    texts, sqls = prior_texts()
    jobs = [(str(f), args.seed, args.target, frozenset(sqls), frozenset(texts)) for f in folders]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, jobs, chunksize=1))

    records = [r for _, rs, _ in results for r in rs]
    kept = Counter(family(r) for r in records)
    designs_with = Counter(f for _, rs, _ in results for f in {family(r) for r in rs})
    by_pool: dict[str, Counter] = {pool: Counter() for pool in POOLS}
    for _, _, bp in results:
        for pool, c in bp.items():
            by_pool[pool] += c
    print(f"{len(records)} records from {len(results)} designs (target {args.target} each)")
    print(f"designs short of the target: {sum(1 for _, rs, _ in results if len(rs) < args.target)}")
    for pool in POOLS:
        tried = ", ".join(f"{k} {n}" for k, n in by_pool[pool].most_common())
        print(f"  {pool}: {kept[pool]} kept, on {designs_with[pool]} designs; versions tried: {tried}")
    print("by shape: " + ", ".join(f"{s} {n}" for s, n in Counter(r["shape"] for r in records).most_common()))
    print("by difficulty: " + ", ".join(f"{s} {n}" for s, n in Counter(r["difficulty"] for r in records).most_common()))
    total = Counter()
    for c in by_pool.values():
        total += c
    print("versions tried, by outcome: " + ", ".join(f"{k} {n}" for k, n in total.most_common()))
    if args.show:
        shown = Counter()
        for r in records:
            f = r["template"]
            if shown[f] < args.show:
                shown[f] += 1
                print(f"\n[{f}] {r['question_id']}\n  {r['question']}\n  {r['gold_sql']}")
    if args.out:
        with args.out.open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
