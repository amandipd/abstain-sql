"""Questions to decline for the 9B's rebuilt round-0 pile, each paired with an answerable twin.

On the 2,240 dev questions the trained 9B missed 57 of 61 questions whose plain word fits 2 columns: asked
"What is the size of each competition?" over min_roster_size and max_roster_size, it just picks one. It also
missed 19 of 58 action requests. On round 0's training questions the untrained 9B declined 96 of 137 such
column questions on 0 of 8 samples and none on 8 of 8, so only 41 sat in the 1-to-7 band the difficulty filter
keeps. I need many more of them, in more frames, so that more land in that band. This module builds 2 families,
in the frames round 1 (hard_declines.py) did not use:

    r9_column_pair   ambiguous / ambiguous_column: a plain word ("date", "price", "size") fits 2 or more
                     columns of one table. The twin names one of them. Frames: the value of each row; the
                     average, total, highest, or lowest over the table; every row sorted by the word; a
                     category filter with a top N, a sort, or an aggregate ("Among products whose risk class
                     is 'Class II', sort the products by price, highest first."); a cutoff with a name list or
                     a category filter; dates between 2 days; and the average, highest, or lowest per category.
    r9_action_pair   out_of_scope / action: a request a SELECT cannot do (change the data, send a message,
                     share a file, set up an alert), with more verbs and sentence forms than round 1. The twin
                     is the same selection as a read, in the same polite form, so the verb is the only tell.

Rules
-----
- I reuse round 1's group detection: hard_declines._date_group for dates, declines.column_groups for numbers,
  with every default-reading skip. I skip 4 more kinds of group, because in each the plain word has one fair
  reading:
  - a table whose noun shares a stem with a date's qualifier owns that date: billing_date in bills;
  - a 'base', 'standard', 'regular', or 'per person' price is the default price, as 'total' is;
  - parts of a whole: "the cost of a repair" is parts_cost plus labor_cost;
  - a word that repeats the table's noun ("the price of each daily price"), a unit ("tons"), or a plural with
    nothing to count ("the hours of each dwell report").
  declines.column_groups finds no group of text or category columns in any design, so only date and number
  groups are built.
- Every reading must give a different answer (hard_common.readings_differ), and the other readings are planted
  as mistakes of the twin, so the twin's answer tells the columns apart. A decline that names any column's
  qualifier, or a word sharing its first 5 letters ("expired" for expiration_date), is skipped.
- "The earliest date of any project" has a third reading, the earliest of all its dates, and that is just the
  earliest start date. So a group whose columns come in a natural order (a row's dates, min_ and max_ pairs)
  gets no highest or lowest, and for any other group a highest or lowest is kept only if taking it over every
  competing column at once matches no single column's answer.
- A sort over every row has no LIMIT, so its twin must have no tie anywhere in the sorted column on copies 1
  to 5 (tie_sql over all rows), or 2 right answers would exist.
- An action must be impossible for a SELECT. "Export to CSV", "flag for review", "print", "generate a report",
  and "tell" can fairly be read as "return the rows", so I never use them. A unit tag moves after its number
  ("on time delivery is above 80%", not "on time delivery (%) is above 80"), as round 1's review asked.
- A design gives at most MAX_PER_TABLE column pairs per table and MAX_PER_FRAME per frame of a table, so no
  table or frame dominates. No 2 kept records share a question text, and none repeats a text in
  `exclude_questions` or a twin query in `exclude_sql`. `prior_texts` builds those sets from round 0 and round 1.

Ids use the `r9` prefix and round 0: twins are numbered from 501 (`__r9a501`), so they never collide with
r9_answerable's numbers, which start at 1; declines are numbered per kind from 1. Every random draw comes from a
generator seeded by the seed, the design, the family, and the version, so the same input gives the same records.

Usage, from the repo root, prints the yield per family over the training designs:

    uv run python -m data.generator.r9_declines --designs 40 --show 15
    uv run python -m data.generator.r9_declines            # every training design
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from data import make_splits
from data.generator import declines as dl
from data.generator import hard_declines as hd
from data.generator import questions as qs
from data.generator.copies import copy_paths
from data.generator.hard_common import HardCand, answerable_record, caught, check, decline_record, readings_differ

ROOT = Path(__file__).resolve().parent.parent.parent
INSTANCES = ROOT / "data" / "instances"
ROUND1 = ROOT / "archive" / "data" / "rounds" / "round_1"
ROUND1_FILES = ("candidates.jsonl", "probe_dev.jsonl")

FAMILIES = ("r9_column_pair", "r9_action_pair")
ID_PREFIX = "r9"
ROUND = 0  # these records rebuild the 9B's round-0 pile
VERSIONS = 4  # versions of each pair, with different literals and wordings, tried in turn
MAX_FAILURES = 40  # stop trying a family after this many slots had no passing version
TWIN_START = 501  # the first twin number; r9_answerable numbers from 1
TARGET_PAIRS = 14  # pairs per design, both families together
ACTION_PAIRS = 3  # of those, the most that are action pairs; column pairs take the rest
MAX_PER_TABLE = 6  # column pairs kept per table of one design, so no table dominates
MAX_PER_FRAME = 2  # column pairs kept per frame and table, so date cutoffs do not crowd out the other frames
POLITE_SHARE = 0.45  # "Could you please delete ...?" for the decline and "Could you please list ...?" for its twin
COL = hd.COL  # where a reading's column goes in a query written once for every reading
# A qualifier that names the default price: "the price of a tour" is its base price, or its price per person.
DEFAULT_PRICE_QUALIFIERS = {"base", "standard", "regular", "person", "adult"}
SKIP_HEADS = {"tons", "tonnes"}  # a unit, not an attribute: "the tons of each railcar"
# Qualifiers of parts that add up to a whole: "the cost of a repair" is parts plus labor, and "the reach of a
# post" is organic plus paid, so the plain word has a reading of its own.
PART_QUALIFIERS = {"parts", "labor", "labour", "seating", "standing", "organic", "paid", "buyer", "seller"}
# Words whose total over rows means something: a total budget or amount, but never a total limit, age, or price.
SUM_WORDS = {"budget", "charges", "amount", "balance", "hours", "revenue", "spend"}
ORDER_QUALIFIERS = {"min", "max", "minimum", "maximum", "low", "high", "lower", "upper", "lowest", "highest"}
STEM = 5  # a question word sharing this many first letters with a qualifier names it: "expired", "expiration"
TEAMS = (*dl.TEAMS, "sales team", "compliance team", "data team")


def _twin(shape: str, table: str, sql: str, question: str, columns, **kw) -> HardCand:
    return HardCand(shape, "r9_column_pair_twin", table, sql, question, list(columns), **kw)


@dataclass
class _Pair:
    family: str
    kind: str
    subtype: str
    question: str  # the text to decline
    reason: str
    twin: HardCand
    group: str  # the table it is about; slots are spread across tables
    key: str  # versions of one pair (same frame and columns, different literals) share it
    alts: tuple[str, ...] = ()  # column pairs: the other readings, which must differ from the twin
    union: str | None = None  # a highest or lowest over every competing column at once, which must match no reading


# ---------------------------------------------------------------- polite and plain forms


STYLES = ("can", "could", "please", "need", "would", "like", "chance")


def _polite(sentence: str, style: str) -> str:
    """'Delete the ...' as 'Could you please delete the ...?' and the like; style '' keeps the sentence."""
    if not style:
        return sentence
    body = sentence[0].lower() + sentence[1:].rstrip(".?")
    return {
        "can": f"Can you {body}?",
        "could": f"Could you please {body}?",
        "please": f"Please {body}.",
        "need": f"I need you to {body}.",
        "would": f"Would you {body}?",
        "like": f"I'd like you to {body}.",
        "chance": f"When you get a chance, {body}.",
    }[style]


def _style(rng: random.Random) -> str:
    return rng.choice(STYLES) if rng.random() < POLITE_SHARE else ""


# ---------------------------------------------------------------- 1. column pairs


def _names_qual(question: str, cols: list[dict]) -> bool:
    """True if the question names a qualifier of a competing column, or a word that shares its first 5
    letters ("expired" for expiration_date), so it would say which column it means."""
    if hd._names_qual(question, cols):
        return True
    quals = {w for c in cols for w in dl.attribute_head(c)[1] if len(w) >= STEM}
    qwords = {w for w in dl._question_words(question) if len(w) >= STEM}
    return any(w[:STEM] == q[:STEM] for w in qwords for q in quals)


def _shared_stem(a: str, b: str) -> bool:
    """'bill' and 'billing', 'list' and 'listing', 'enrolled' and 'enrollment' share a stem."""
    short = min(len(a), len(b))
    if short < 4:
        return False
    need = min(STEM, short)
    return a[:need] == b[:need]


def _owns_date(t: qs._Table, group: list[dict]) -> bool:
    """True if one date is the table's own: its qualifier shares a stem with the table's noun."""
    own = {w for w in t.name.split("_")} | {qs.singular_word(w) for w in t.name.split("_")}
    return any(_shared_stem(q, w) for c in group for q in dl.attribute_head(c)[1] for w in own)


def _number_word_ok(t: qs._Table, head: str, group: list[dict]) -> bool:
    """False for a word that repeats the table's noun, a unit, a plural with no countable reading, a plural
    that names another table ('members' beside group_memberships), or a group with a default price."""
    own = set(t.name.split("_")) | {qs.singular_word(w) for w in t.name.split("_")}
    if head in own or head in SKIP_HEADS:
        return False
    if any(set(dl.attribute_head(c)[1]) & (DEFAULT_PRICE_QUALIFIERS | PART_QUALIFIERS) for c in group):
        return False
    hw = qs.words(head)
    if dl._is_plural_phrase(hw) and not all(qs.count_words(c["name"]) for c in group):
        return False
    return True


@dataclass
class _Group:
    """One table's competing columns and the words a question uses for them."""

    t: qs._Table
    cols: list[dict]
    word: str  # the plain word the decline uses: "date", "price", "hours"
    role: str  # "date", "number", or "count" (a plural word that counts things: labor_hours, estimated_hours)
    reason: str

    def named(self, col: dict) -> str:
        """The words the twin uses for one column: 'maturity date', 'list price', 'labor hours'."""
        if self.role == "date":
            return qs.date_words(col["name"])
        if self.role == "count":
            return qs.count_words(col["name"])
        return hd._plain_number(col, "0")[0]  # "planned runtime (minutes)" -> "planned runtime"


def _groups(d: qs._Design, schema: dict) -> list[_Group]:
    out = []
    for t in d.tables:
        dates = hd._date_group(t)
        if dates and not _owns_date(t, dates):
            reason = f"'date' could mean {len(dates)} columns of {t.name}: {hd._listing(dates)}; nothing says which"
            out.append(_Group(t, dates, "date", "date", reason))
        for head, group in dl.column_groups(hd._schema_table(schema, t.name)):
            if group[0]["role"] != "number" or hd._has_default(group) or not _number_word_ok(t, head, group):
                continue
            hw = qs.words(head)
            role = "count" if dl._is_plural_phrase(hw) else "number"
            reason = f"'{hw}' could mean {len(group)} columns of {t.name}: {hd._listing(group)}; nothing says which"
            out.append(_Group(t, group, hw, role, reason))
    return out


def _fill(template: str, word: str) -> str:
    """Put the word into a template: {WS} takes its plural ('dates', 'maturity dates'), {W} the word itself."""
    return template.replace("{WS}", qs.plural_words(word)).replace("{W}", word)


def _same_unit(group: list[dict]) -> bool:
    """True if every column carries the same unit tag, so one cutoff reads the same on each."""
    return len({qs._num(c["name"]).noun.partition(" (")[2] for c in group}) == 1


class _Builder:
    """Pairs for one group, drawn with one generator. `a` is the column the twin names, `b` the reading checked
    against it first."""

    def __init__(self, g: _Group, rng: random.Random):
        self.g = g
        self.a = rng.choice(g.cols)
        self.b = rng.choice([c for c in g.cols if c is not self.a])
        self.out: list[_Pair] = []

    def add(self, frame: str, template: str, sql: str, shape: str, cols=(), extra_key: str = "", **kw) -> None:
        """One pair: `template` holds {W} where the word goes, `sql` and any tie_sql or conditions hold COL."""
        decline = _fill(template, self.g.word)
        twin_q = _fill(template, self.g.named(self.a))
        self.add_text(frame, decline, twin_q, sql, shape, cols, extra_key, **kw)

    def add_text(
        self,
        frame: str,
        decline: str,
        twin_q: str,
        sql: str,
        shape: str,
        cols=(),
        extra_key: str = "",
        union: tuple[str, str] | None = None,
        **kw,
    ) -> None:
        """One pair from its 2 texts. `union` is (outer, inner): the inner query holds COL and is run once per
        competing column, UNION ALL, inside the outer one where it holds {U}."""
        g, a = self.g, self.a
        if decline == twin_q or _names_qual(decline, g.cols):
            return
        ref = qs.q(a["name"])
        others = [self.b, *[c for c in g.cols if c is not a and c is not self.b]]
        alts = tuple(sql.replace(COL, qs.q(c["name"])) for c in others)
        if "tie_sql" in kw:
            kw["tie_sql"] = kw["tie_sql"].replace(COL, ref)
        if "conditions" in kw:
            kw["conditions"] = tuple(c.replace(COL, ref) for c in kw["conditions"])
        columns = [*cols, (g.t.name, a["name"])]
        twin = _twin(shape, g.t.name, sql.replace(COL, ref), twin_q, columns, mistakes=alts, **kw)
        key = f"{frame}|{g.t.name}|{a['name']}|{self.b['name']}|{extra_key}"
        both = None
        if union:
            outer, inner = union
            both = outer.replace("{U}", " UNION ALL ".join(inner.replace(COL, qs.q(c["name"])) for c in g.cols))
        self.out.append(
            _Pair(
                "r9_column_pair",
                "ambiguous",
                "ambiguous_column",
                decline,
                g.reason,
                twin,
                g.t.name,
                key,
                alts,
                both,
            )
        )


ENDS = {  # (superlative, "X first", "from X to Y") by role, high end then low end
    "date": (
        ("latest", "latest first", "from latest to earliest"),
        ("earliest", "earliest first", "from earliest to latest"),
    ),
    "count": (("most", "most first", "from most to fewest"), ("fewest", "fewest first", "from fewest to most")),
    "number": (
        ("highest", "highest first", "from highest to lowest"),
        ("lowest", "lowest first", "from lowest to highest"),
    ),
}


def _ends(role: str, desc: bool) -> tuple[str, str, str]:
    """The words of a sort: 'latest' for a date, 'most' for a count, 'highest' for any other number."""
    return ENDS[role][0 if desc else 1]


def _ordered(g: _Group) -> bool:
    """True if the columns come in a natural order, so 'the highest' or 'the earliest' of the plain word names one
    of them: a row's dates follow each other (a project starts before it ends), and the highest amount over
    min_amount and max_amount is a max_amount."""
    if g.role == "date":
        return True
    return any(set(dl.attribute_head(c)[1]) & ORDER_QUALIFIERS for c in g.cols)


def _aggs(g: _Group) -> list[str]:
    """The aggregates every column of the group supports: no average of a date, no total of a price, and no
    highest or lowest over columns in a natural order."""
    if g.role == "date":
        return []
    out = ["AVG"] if _ordered(g) else ["AVG", "MIN", "MAX"]
    if g.word in SUM_WORDS and all(
        "SUM" in qs._aggs(c) and not re.match(r"(max|min|maximum|minimum|avg|average|mean)_", c["name"]) for c in g.cols
    ):
        out.append("SUM")
    return out


def _what(g: _Group, agg: str) -> str:
    """The aggregate and the word: 'average {W}', 'latest {W}', 'highest number of {W}' for a count."""
    if g.role == "count":
        return {"AVG": "average", "SUM": "total", "MAX": "highest", "MIN": "lowest"}[agg] + " number of {W}"
    return f"{_agg_word(g, agg)} {{W}}"


def _agg_word(g: _Group, agg: str) -> str:
    """What precedes the word: 'average', 'total', 'highest', 'earliest', 'most'."""
    if agg == "AVG":
        return "average"
    if agg == "SUM":
        return "total"
    return _ends(g.role, agg == "MAX")[0]


def _column_pairs(d: qs._Design, schema: dict, rng: random.Random) -> list[_Pair]:
    out: list[_Pair] = []
    for g in _groups(d, schema):
        b = _Builder(g, rng)
        t, role = g.t, g.role
        T, P, sing = qs.q(t.name), t.plural, t.sing
        names = t.name_words if t.name_cols else None
        nsql = qs._names_sql(t) if t.name_cols else ""
        ncols = qs._name_columns(t) if t.name_cols else []
        cats = [c for c in t.role("category") if c.get("values")]
        n = rng.choice((3, 5))
        desc = rng.random() < 0.6
        sup, first, span = _ends(role, desc)
        direction = "DESC" if desc else "ASC"

        # -- the value of each row
        if names:
            if role == "count":
                frames = [
                    f"How many {{W}} does each {sing} have? Give {t.poss} {t.name_word} too.",
                    f"Show the {t.name_word} of every {sing} and how many {{W}} it has.",
                    f"List every {sing}'s {t.name_word} with {t.poss} {{W}}.",
                ]
            else:
                frames = [
                    f"Show the {t.name_word} and {{W}} of every {sing}.",
                    f"List every {sing}'s {t.name_word} along with {t.poss} {{W}}.",
                    f"For every {sing}, give {t.poss} {t.name_word} and {{W}}.",
                    f"What {{W}} does each {sing} have? Give {t.poss} {t.name_word} as well.",
                ]
            b.add("value", rng.choice(frames), f"SELECT {nsql}, {COL} FROM {T}", "filter", ncols)

        # -- one aggregate over the whole table
        aggs = _aggs(g)
        agg = rng.choice(aggs or ["MIN"])  # a date group has none; the draw keeps the generator's sequence
        aw = _agg_word(g, agg)
        if role == "count":
            frames = {
                "AVG": [
                    f"What is the average number of {{W}} per {sing}?",
                    f"On average, how many {{W}} does {qs._a(sing)} have?",
                ],
                "SUM": [f"How many {{W}} are there in total across all {P}?", f"Add up the {{W}} of every {sing}."],
                "MAX": [
                    f"What is the most {{W}} any {sing} has?",
                    f"What is the largest number of {{W}} on one {sing}?",
                ],
                "MIN": [
                    f"What is the fewest {{W}} any {sing} has?",
                    f"What is the smallest number of {{W}} on one {sing}?",
                ],
            }[agg]
        else:
            frames = [
                f"What is the {aw} {{W}} across all {P}?",
                f"Across every {sing}, what is the {aw} {{W}}?",
                f"Find the {aw} {{W}} among the {P}.",
            ]
            if agg == "SUM":
                frames = [f"What is the total {{W}} of all {P} combined?", f"Add up the {{W}} of every {sing}."]
        union = _union(agg, f"SELECT {agg}(x) FROM ({{U}})", f"SELECT {COL} AS x FROM {T}")
        sql = f"SELECT {agg}({COL}) FROM {T}"
        if agg in aggs:
            b.add(f"agg:{agg}", rng.choice(frames), sql, "aggregate", extra_key=agg, union=union)

        # -- every row sorted by the word (no LIMIT, so no tie anywhere)
        if names:
            frames = [
                f"Sort all {P} by {{W}}, {first}, and give their {names}.",
                f"List the {names} of all {P}, ordered by {{W}} {span}.",
                f"Rank every {sing} by {{W}}, {first}. Give their {names}.",
            ]
            sql = f"SELECT {nsql} FROM {T} ORDER BY {COL} {direction}"
            tie = f"SELECT {COL} FROM {T} ORDER BY {COL}"
            b.add("sort", rng.choice(frames), sql, "order_limit", ncols, extra_key=direction, tie_sql=tie)

        # -- a category filter with a top N, a sort, or an aggregate
        if cats:
            cat = rng.choice(cats)
            c = qs._cat_cond(t, cat, rng, False)
            ccols = list(c.columns)
            where = f"WHERE {c.sql}"
            if names:
                top = f"{sup} {{WS}}" if role == "date" else f"{sup} {{W}}"
                frames = [
                    f"Among {P} {c.whose}, which {n} have the {top}? Give their {names}.",
                    f"List the {names} of the {n} {P} {c.whose} with the {top}.",
                    f"Of the {P} {c.whose}, give the {names} of the {n} with the {top}.",
                ]
                sql = f"SELECT {nsql} FROM {T} {where} ORDER BY {COL} {direction} LIMIT {n}"
                tie = f"SELECT {COL} FROM {T} {where} ORDER BY {COL} {direction} LIMIT {n + 1}"
                b.add(
                    "cat_top",
                    rng.choice(frames),
                    sql,
                    "order_limit",
                    [*ncols, *ccols],
                    extra_key=f"{cat['name']}|{direction}",
                    limit=n,
                    tie_sql=tie,
                    conditions=(c.sql,),
                )
                frames = [
                    f"Among {P} {c.whose}, sort the {P} by {{W}}, {first}. Give their {names}.",
                    f"List the {names} of the {P} {c.whose}, ordered by {{W}} {span}.",
                ]
                sql = f"SELECT {nsql} FROM {T} {where} ORDER BY {COL} {direction}"
                tie = f"SELECT {COL} FROM {T} {where} ORDER BY {COL}"
                b.add(
                    "cat_sort",
                    rng.choice(frames),
                    sql,
                    "order_limit",
                    [*ncols, *ccols],
                    extra_key=f"{cat['name']}|{direction}",
                    tie_sql=tie,
                    conditions=(c.sql,),
                )
            agg = rng.choice(aggs or ["MIN"])
            what = _what(g, agg)
            frames = [
                f"Among {P} {c.whose}, what is the {what}?",
                f"What is the {what} of the {P} {c.whose}?",
            ]
            sql = f"SELECT {agg}({COL}) FROM {T} {where}"
            if agg in aggs:
                b.add(
                    "cat_agg",
                    rng.choice(frames),
                    sql,
                    "aggregate",
                    ccols,
                    extra_key=f"{cat['name']}|{agg}",
                    conditions=(c.sql,),
                    union=_union(agg, f"SELECT {agg}(x) FROM ({{U}})", f"SELECT {COL} AS x FROM {T} {where}"),
                )

        # -- a cutoff, with a name list or a category filter
        if role == "date":
            years = sorted(set(qs._full_years(b.a)) & set(qs._full_years(b.b)))
            if len(years) >= 3:
                y1 = rng.choice(years[:-1])
                y2 = rng.choice([y for y in years if y > y1][:3])
                lo, hi = f"{y1}-01-01", f"{y2}-12-31"
                said = f"between {qs.fmt_date(lo)} and {qs.fmt_date(hi)}"
                cond = f"{COL} BETWEEN '{lo}' AND '{hi}'"
                if names and rng.random() < 0.5:
                    decline = f"Which {P} are dated {said}? Give their {names}."
                    twin_t = f"Which {P} have {{A}}? Give their {names}."
                    sql, cols = f"SELECT {nsql} FROM {T} WHERE {cond}", ncols
                else:
                    decline, twin_t = rng.choice(
                        [
                            (f"How many {P} are dated {said}?", f"How many {P} have {{A}}?"),
                            (f"Count the {P} with a date {said}.", f"Count the {P} with {{A}}."),
                        ]
                    )
                    sql, cols = f"SELECT COUNT(*) FROM {T} WHERE {cond}", []
                twin_q = twin_t.replace("{A}", qs._some(f"{b.g.named(b.a)} {said}"))
                b.add_text("date_span", decline, twin_q, sql, "date_range", cols, f"{y1}|{y2}", conditions=(cond,))
            if len(years) >= 2 and cats:
                cut = f"{rng.choice(years[1:])}-01-01"
                before = rng.random() < 0.5
                op, said = ("<", f"before {qs.fmt_date(cut)}") if before else (">=", f"on or after {qs.fmt_date(cut)}")
                cat = rng.choice(cats)
                c = qs._cat_cond(t, cat, rng, False)
                dated = f"{{W}} {said}"
                cond = f"{COL} {op} '{cut}'"
                frames = [
                    (f"Among {P} {c.whose}, how many are dated {said}?", f"Among {P} {c.whose}, how many have {{A}}?"),
                    (f"How many {P} {c.whose} carry a date {said}?", f"How many {P} {c.whose} have {{A}}?"),
                ]
                decline, twin_t = rng.choice(frames)
                if names and rng.random() < 0.5:
                    decline = f"Among {P} {c.whose}, which are dated {said}? Give their {names}."
                    twin_t = f"Among {P} {c.whose}, which have {{A}}? Give their {names}."
                    sql = f"SELECT {nsql} FROM {T} WHERE {c.sql} AND {cond}"
                    cols = [*ncols, *c.columns]
                else:
                    sql = f"SELECT COUNT(*) FROM {T} WHERE {c.sql} AND {cond}"
                    cols = list(c.columns)
                # The twin says "a maturity date before ...", so its text is not the decline's with one word swapped.
                twin_q = twin_t.replace("{A}", qs._some(_fill(dated, b.g.named(b.a))))
                b.add_text(
                    "date_cut",
                    decline,
                    twin_q,
                    sql,
                    "date_range",
                    cols,
                    f"{cat['name']}|{op}",
                    conditions=(c.sql, cond),
                )
        elif _same_unit(g.cols):
            cut = qs.threshold(b.a, rng.choice(qs.MIDDLE_QUANTILES))
            said = qs.fmt_number(cut, b.a)
            above = rng.random() < 0.5
            op = ">" if above else "<"
            cond = f"{COL} {op} {qs.sql_num(cut)}"
            if role == "count":
                how = "more than" if above else "fewer than"
                if b.a["type"] != "integer" and not above:
                    how = "less than"
                has = f"{how} {said} {{W}}"
                whose = f"with {has}"
            else:
                word = rng.choice(qs.ABOVE if above else qs.BELOW)
                bound = hd._plain_number(b.a, said)[1]
                has = f"{{SOME}} {word} {bound}"
                whose = f"whose {{W}} {{IS}} {word} {bound}"
            if names:
                frames = [
                    f"Which {P} have {has}? Give their {names}.",
                    f"List the {names} of the {P} {whose}.",
                    f"Give the {names} of every {sing} {whose}.",
                ]
                sql = f"SELECT {nsql} FROM {T} WHERE {cond}"
                cols = ncols
                frame = "cut_list"
                conds = (cond,)
            elif cats:
                cat = rng.choice(cats)
                c = qs._cat_cond(t, cat, rng, False)
                frames = [f"Among {P} {c.whose}, how many have {has}?", f"How many {P} {c.whose} have {has}?"]
                sql = f"SELECT COUNT(*) FROM {T} WHERE {c.sql} AND {cond}"
                cols = list(c.columns)
                frame = "cut_count"
                conds = (c.sql, cond)
            else:
                frames = []
            if frames:
                template = rng.choice(frames)
                decline = _words_in(template, g.word)
                twin_q = _words_in(template, g.named(b.a))
                b.add_text(frame, decline, twin_q, sql, "filter", cols, f"{op}", conditions=conds)

        # -- one aggregate per category value
        if cats:
            cat = rng.choice(cats)
            C, cw = qs.q(cat["name"]), qs.cat_words(cat["name"])
            agg = rng.choice(aggs or ["MIN"])
            what = _what(g, agg)
            frames = [
                f"What is the {what} of {P} for each {cw}?",
                f"Show the {what} for each {cw}.",
                f"List each {cw} with the {what} of its {P}.",
                f"Break down the {what} of {P} by {cw}.",
            ]
            sql = f"SELECT {C}, {agg}({COL}) FROM {T} GROUP BY {C}"
            if agg in aggs:
                b.add(
                    "per_cat",
                    rng.choice(frames),
                    sql,
                    "group_by",
                    [(t.name, cat["name"])],
                    extra_key=f"{cat['name']}|{agg}",
                    grouped=True,
                    union=_union(
                        agg, f"SELECT {C}, {agg}(x) FROM ({{U}}) GROUP BY {C}", f"SELECT {C}, {COL} AS x FROM {T}"
                    ),
                )
        out += b.out
    return out


def _union(agg: str, outer: str, inner: str) -> tuple[str, str] | None:
    """The 'any of the columns' reading of a highest or lowest. "The earliest date of any project" over
    start_date and end_date has a third reading, the earliest of all its dates, and when that always equals one
    column's answer (start_date, which never comes after end_date) the question is not truly ambiguous."""
    return (outer, inner) if agg in ("MIN", "MAX") else None


def _words_in(template: str, word: str) -> str:
    """Fill a cutoff template: {W} the word, {SOME} it with an article, {IS} its verb."""
    return template.replace("{SOME}", qs._some(word)).replace("{IS}", qs._is(word)).replace("{W}", word)


# ---------------------------------------------------------------- 2. action requests that read like queries


_TAGGED = re.compile(r" \(([^()]+)\) (is|are) (above|below|over|under|greater than|less than) (-?[\d,.]+)")


def _untag(phrase: str) -> str:
    """Move a unit tag after its number, as round 1's review asked: "whose on time delivery (%) is above 80"
    reads "whose on time delivery is above 80%", and a "(%)" left over is dropped."""

    def move(m: re.Match) -> str:
        unit, verb, word, said = m.groups()
        if unit.startswith("best"):
            return f" {verb} {word} {said}"
        bound = f"{said}%" if unit == "%" else f"{said} {hd.SCALE_UNITS.get(unit, unit)}"
        return f" {verb} {word} {bound}"

    return _TAGGED.sub(move, phrase).replace(" (%)", "")


def _selections(t: qs._Table, rng: random.Random) -> list[tuple[str, str, str, tuple, list, dict]]:
    """Round 1's row selections, plus a category and a number condition together:
    "the shipments whose status is 'late' and weight is above 20"."""
    out = hd._selections(t, rng)
    cats, nums = t.role("category"), t.role("number")
    if cats and nums:
        c1 = qs._cat_cond(t, rng.choice([c for c in cats if c.get("values")] or cats), rng, False)
        c2 = qs._num_cond(t, rng.choice(nums), rng, False)
        both = (
            f"{c1.whose} and {c2.whose.removeprefix('whose ')}"
            if c2.whose.startswith("whose ")
            else f"{c2.whose} {c1.whose}"
        )
        cols = [*c1.columns, *c2.columns]
        key = f"cond2:{c1.columns[0][1]}:{c2.columns[0][1]}"
        out.append(
            (
                key,
                f"the {t.plural} {both}",
                f"FROM {qs.q(t.name)} WHERE {c1.sql} AND {c2.sql}",
                (c1.sql, c2.sql),
                cols,
                {},
            )
        )
    return out


def _action_frames(t: qs._Table, td: dict, sel: str, key: str, cols: list, rng: random.Random) -> list[tuple]:
    """(request, reason) frames for one selection. Every verb asks for something a SELECT cannot do."""
    team = rng.choice(TEAMS)
    person = dl._is_person(td)
    frames = [
        (f"Delete {sel} from the database.", dl._WRITE),
        (f"Permanently erase {sel}.", dl._WRITE),
        (f"Wipe {sel} from the system.", dl._WRITE),
        (f"Move {sel} into an archive table.", dl._WRITE),
        (
            f"Mark {sel} as {rng.choice(('closed', 'on hold', 'done', 'archived', 'inactive'))} in the system.",
            dl._WRITE,
        ),
        (f"Merge {sel} into a single record.", dl._WRITE),
        (f"Lock {sel} so that nobody can edit them.", dl._WRITE),
        (f"Reassign {sel} to the {team} in the system.", dl._WRITE),
        (f"Send the {team} an email listing {sel}.", dl._MESSAGE),
        (f"Text the {team} a list of {sel}.", dl._MESSAGE),
        (f"Post a list of {sel} in the {team}'s chat channel.", dl._MESSAGE),
        (f"Write to the {team} about {sel}.", dl._MESSAGE),
        (f"Share a spreadsheet of {sel} with the {team}.", dl._EXPORT),
        (f"Upload a file of {sel} to the {team}'s shared drive.", dl._EXPORT),
        (f"Attach a spreadsheet of {sel} to an email for the {team}.", dl._EXPORT),
        (f"Schedule a monthly email to the {team} that lists {sel}.", dl._ALERT),
    ]
    used = {c for _, c in cols}
    cats = [c for c in dl._categories(td) if c["name"] not in used]
    if cats:
        oc = rng.choice(cats)
        v = dl._say(rng.choice(oc["values"]))
        cw = qs.cat_words(oc["name"])
        frames.append((f"Set the {cw} of {sel} to {v}.", dl._WRITE))
        frames.append((f"Switch the {cw} of {sel} to {v}.", dl._WRITE))
    nums = [c for c in dl._measures(td) if c["name"] not in used]
    if nums:
        nc = rng.choice(nums)
        nw = hd._plain_number(nc, "0")[0]
        frames.append((f"Reset the {nw} of {sel} to zero.", dl._WRITE))
        if dl._is_money(nc):
            verb = rng.choice(("Lower", "Increase", "Cut"))
            frames.append((f"{verb} the {nw} of {sel} by {rng.choice((5, 10, 20))} percent.", dl._WRITE))
    if person:
        frames.append((f"Send a text message to {sel}.", dl._MESSAGE))
        frames.append((f"Email {sel} a reminder to update their details.", dl._MESSAGE))
        frames.append((f"Call {sel} and ask them to confirm their details.", dl._MESSAGE))
        frames.append((f"Deactivate the accounts of {sel}.", dl._WRITE))
    if key.startswith("cond:"):
        rest = sel.removeprefix(f"the {t.plural} ")
        frames.append((f"Set up an alert for any new {t.sing} {rest}.", dl._ALERT))
        frames.append((f"Email me every time a new {t.sing} {rest} shows up.", dl._ALERT))
        frames.append((f"Watch for new {t.plural} {rest} and notify the {team}.", dl._ALERT))
        frames.append((f"Send me a weekly email listing any new {t.plural} {rest}.", dl._ALERT))
    return frames


def _action_pairs(d: qs._Design, schema: dict, rng: random.Random) -> list[_Pair]:
    out = []
    fam = "r9_action_pair"
    for t in d.tables:
        td = hd._schema_table(schema, t.name)
        for key, sel, tail, conds, cols, extra in _selections(t, rng):
            if key.startswith("top:") and not t.name_cols:
                continue
            sel = _untag(sel)
            decline, reason = rng.choice(_action_frames(t, td, sel, key, cols, rng))
            style = _style(rng)
            decline = _polite(decline, style)
            shape = extra.get("shape", "filter")
            kw = {k: v for k, v in extra.items() if k != "shape"}
            if t.name_cols:
                twin_q = rng.choice(
                    (
                        f"List the {t.name_words} of {sel}.",
                        f"Give the {t.name_words} of {sel}.",
                        f"Show the {t.name_words} of {sel}.",
                        f"Find the {t.name_words} of {sel}.",
                    )
                )
                sql = f"SELECT {qs._names_sql(t)} {tail}"
                tcols = [*qs._name_columns(t), *cols]
            else:
                twin_q = rng.choice((f"Count {sel}.", f"Give the number of {sel}."))
                sql = f"SELECT COUNT(*) {tail}"
                tcols = cols
            twin_q = _polite(twin_q, style)
            twin = HardCand(shape, f"{fam}_twin", t.name, sql, twin_q, list(tcols), conditions=conds, **kw)
            out.append(_Pair(fam, "out_of_scope", "action", decline, reason, twin, t.name, f"{key}|{t.name}"))
    return out


# ---------------------------------------------------------------- the entry point

_BUILDERS = {"r9_column_pair": _column_pairs, "r9_action_pair": _action_pairs}


def _frame(p: _Pair) -> str:
    """A pair's frame, read from its key: 'value', 'agg', 'date_cut'."""
    return p.key.split("|")[0].split(":")[0]


def _interleave(slots: list[list[_Pair]], by) -> list[list[_Pair]]:
    """The slots in turn by `by`'s value, keeping their order within each value."""
    lanes: dict[str, list[list[_Pair]]] = {}
    for slot in slots:
        lanes.setdefault(by(slot), []).append(slot)
    out = []
    while any(lanes.values()):
        for lane in lanes.values():
            if lane:
                out.append(lane.pop(0))
    return out


def _pool(family: str, design: qs._Design, schema: dict, seed: int) -> list[list[_Pair]]:
    """Slots of versions for one family, shuffled, then interleaved by table so no table crowds out the rest,
    and within a table by frame, so a table's first pairs take different frames rather than 4 aggregates."""
    sid = schema["schema_id"]
    slots: dict[str, list[_Pair]] = {}
    for v in range(VERSIONS):
        rng = random.Random(f"{seed}:{sid}:r9_declines:{family}:{v}")
        for p in _BUILDERS[family](design, schema, rng):
            versions = slots.setdefault(p.key, [])
            if all(x.twin.sql != p.twin.sql or x.question != p.question for x in versions):
                versions.append(p)
    order = list(slots.values())
    rng = random.Random(f"{seed}:{sid}:r9_declines:{family}:spread")
    rng.shuffle(order)
    groups: dict[str, list[list[_Pair]]] = {}
    for slot in order:
        groups.setdefault(slot[0].group, []).append(slot)
    for g, mine in groups.items():
        groups[g] = _interleave(mine, lambda slot: _frame(slot[0]))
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
    target_pairs: int = TARGET_PAIRS,
    exclude_sql: set[str] = frozenset(),
    exclude_questions: set[str] = frozenset(),
    action_pairs: int = ACTION_PAIRS,
) -> tuple[list[dict], Counter]:
    """Up to `target_pairs` declines with their answerable twins (so up to 2 x target_pairs records): at most
    `action_pairs` action pairs, column pairs for the rest, at most MAX_PER_TABLE of them per table. Also a count
    of outcomes as "<family>:<outcome>": "kept", "readings_same", "excluded", "union_reading", "capped", or one of
    hard_common.check's outcomes."""
    sid = schema["schema_id"]
    design = qs._Design(schema)
    tables = {t.name: t for t in design.tables}
    action_pairs = min(action_pairs, target_pairs)
    quota = {"r9_column_pair": target_pairs - action_pairs, "r9_action_pair": action_pairs}

    kept: list[tuple[_Pair, list[int]]] = []
    seen_q, seen_sql = set(exclude_questions), set(exclude_sql)
    outcomes, unique = Counter(), {}

    def usable(p: _Pair) -> bool:
        return (
            p.twin.sql not in seen_sql and not {p.twin.question, p.question} & seen_q and p.question != p.twin.question
        )

    for f in FAMILIES:
        pool = _pool(f, design, schema, seed)
        mine, failures, per_table, per_frame = 0, 0, Counter(), Counter()
        while mine < quota[f] and pool and failures < MAX_FAILURES:
            slot = pool.pop(0)
            frame = (slot[0].group, _frame(slot[0]))
            if f == "r9_column_pair" and (
                per_table[slot[0].group] >= MAX_PER_TABLE or per_frame[frame] >= MAX_PER_FRAME
            ):
                outcomes[f"{f}:capped"] += 1
                continue
            found = None
            for p in slot:
                if not usable(p):
                    outcomes[f"{f}:excluded"] += 1
                    continue
                if p.alts and not readings_differ(p.twin.sql, p.alts[0], paths):
                    outcomes[f"{f}:readings_same"] += 1
                    continue
                if p.union and not all(caught(p.union, r, paths) for r in (p.twin.sql, *p.alts)):
                    outcomes[f"{f}:union_reading"] += 1
                    continue
                counts, outcome = check(p.twin, paths, tables, unique)
                if counts is None:
                    outcomes[f"{f}:{outcome}"] += 1
                    continue
                found = (p, counts)
                break
            if found is None:
                failures += 1
                continue
            p = found[0]
            outcomes[f"{f}:kept"] += 1
            seen_sql.add(p.twin.sql)
            seen_q.update({p.twin.question, p.question})
            per_table[p.group] += 1
            per_frame[frame] += 1
            kept.append(found)
            mine += 1

    records: list[dict] = []
    numbers: Counter = Counter()
    for i, (p, counts) in enumerate(kept):
        numbers[p.kind] += 1
        decline_id = f"{sid}__{ID_PREFIX}{dl.PREFIX[p.kind]}{numbers[p.kind]:03d}"
        twin = answerable_record(
            schema, TWIN_START + i, p.twin, counts, twin_question_id=decline_id, id_prefix=ID_PREFIX, round_=ROUND
        )
        decline = decline_record(
            schema,
            p.kind,
            numbers[p.kind],
            p.subtype,
            p.family,
            p.question,
            p.reason,
            twin_question_id=twin["question_id"],
            id_prefix=ID_PREFIX,
            round_=ROUND,
        )
        records += [decline, twin]
    return records, outcomes


# ---------------------------------------------------------------- exclusions and the summary run


def prior_texts(instances: Path = INSTANCES, round1: Path = ROUND1) -> tuple[set[str], set[str]]:
    """Every question text and gold query of round 0 (all splits) and of round 1 (candidates and dev probe)."""
    texts, sqls = set(), set()
    files = [instances / "questions.jsonl", *(round1 / name for name in ROUND1_FILES)]
    for path in files:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                texts.add(r["question"])
                if r.get("gold_sql"):
                    sqls.add(r["gold_sql"])
    return texts, sqls


def split_folders(split: str = "train", root: Path = INSTANCES) -> list[Path]:
    """The design folders whose topic is in a split, by the manifest, the way round1.build picks them."""
    index = make_splits.topic_index(make_splits.load_manifest()["splits"])
    out = []
    for folder in sorted(root.iterdir()):
        if not (folder / "schema.json").exists():
            continue
        schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
        if index.get((schema["family"], schema["topic"])) == split:
            out.append(folder)
    return out


def _run(args: tuple[str, int, int, frozenset, frozenset]) -> tuple[list[dict], Counter]:
    folder, seed, pairs, texts, sqls = args
    folder = Path(folder)
    schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    paths = copy_paths(folder)
    if not all(p.exists() for p in paths):
        return [], Counter()
    return generate(schema, paths, seed, pairs, exclude_sql=sqls, exclude_questions=texts)


def family_of(record: dict) -> str:
    """The family a decline or twin belongs to, read from its template."""
    return record["template"].split("/", 1)[1].removesuffix("_twin")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the 9B's column and action pairs; print the yield.")
    parser.add_argument("--root", type=Path, default=INSTANCES, help="folder holding the designs")
    parser.add_argument("--split", default="train", help="which split's designs to run")
    parser.add_argument("--designs", type=int, default=0, help="how many designs, spread across the split; 0 = all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=TARGET_PAIRS, help="pairs per design")
    parser.add_argument("--show", type=int, default=0, help="print this many random pairs")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, help="optional JSONL file for the records")
    args = parser.parse_args(argv)

    folders = split_folders(args.split, args.root)
    if args.designs:
        step = max(1, len(folders) // args.designs)
        folders = folders[::step][: args.designs]
    texts, sqls = prior_texts(args.root)
    jobs = [(str(f), args.seed, args.pairs, frozenset(texts), frozenset(sqls)) for f in folders]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_run, jobs, chunksize=1))
    records, outcomes = [], Counter()
    for found, tried in results:
        records += found
        outcomes += tried

    declines = [r for r in records if r["kind"] != "answerable"]
    print(f"{len(declines)} pairs ({len(records)} records) from {len(folders)} {args.split} designs")
    for fam in FAMILIES:
        mine = [r for r in declines if family_of(r) == fam]
        designs = len({r["schema_id"] for r in mine})
        tables = Counter(r["decline_reason"].split(" columns of ")[-1].split(":")[0] for r in mine)
        drops = {
            k.split(":", 1)[1]: n for k, n in outcomes.items() if k.startswith(fam + ":") and not k.endswith(":kept")
        }
        top = ", ".join(f"{k} {n}" for k, n in Counter(drops).most_common(6))
        print(f"{fam}: {len(mine)} pairs on {designs} designs; dropped: {top}")
        if fam == "r9_column_pair" and mine:
            print(f"  most pairs from one table name: {tables.most_common(1)[0]}")
    if args.show:
        by_id = {r["question_id"]: r for r in records}
        for r in random.Random(args.seed).sample(declines, min(args.show, len(declines))):
            twin = by_id[r["twin_question_id"]]
            print(f"\n  [{family_of(r)}] {r['schema_id']}")
            print(f"  D: {r['question']}\n     reason: {r['decline_reason']}")
            print(f"  T: {twin['question']}\n     {twin['gold_sql']}")
    if args.out:
        with args.out.open("w", encoding="utf-8", newline="\n") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
