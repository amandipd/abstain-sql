"""Harder answerable questions for round 1, aimed at the round-0 failures (plan step 7.3).

The round-0 2B got 61% of answerable questions right, and its logic errors bunched in a few patterns
(results/rounds/round_0_failure_slices/A1_wrong_sql.md): it grouped by a row's name where an attribute was asked,
returned one overall answer where one row per group was asked (6 of 9 "best in each group" questions missed),
listed rows where a count was asked, mixed up WHERE and HAVING, and skipped the middle table of a join chain. I
wrote one family of questions per failure, SQL first, with round 0's English helpers, so the wording reads the
same way round 0's does:

    r1_top1_per_group      the single highest or lowest row in each category value, or under each parent
    r1_group_by_parent     a child table grouped by an attribute of its parent, with a name or same-word decoy
    r1_exists              parents with at least one child that matches a condition (EXISTS)
    r1_not_exists          parents with no child that matches a condition (NOT EXISTS)
    r1_where_and_having    a row filter in WHERE and a group filter in HAVING, both needed
    r1_two_step_join       3 tables in a row, grouped or filtered by the top table
    r1_twin_count/which    one filter asked twice: "How many ...?" and "Which ...?", linked as twins

Every candidate carries planted mistakes (hard_common.HardCand): the plausible wrong query for that failure, such
as the global top 1 for a per-group question, or GROUP BY on the foreign key instead of the parent's attribute.
hard_common.check keeps a candidate only if it passes every round-0 keep rule and the reward's checker judges
every mistake wrong on copies 1 to 5. So a question that cannot tell the mistake from the right answer is dropped.

Shapes reuse round 0's names (questions.SHAPES), so reports stay comparable; templates are `<shape>/r1_<pattern>`.

Usage, from the repo root, prints the yield per family over a sample of designs:

    uv run python -m data.generator.hard_answerable --designs 40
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

from data.generator import hard_common as hc
from data.generator import questions as qs
from data.generator.copies import copy_paths
from data.generator.hard_common import HardCand
from data.generator.questions import (
    _COND_BUILDERS,
    _a,
    _agg_phrase,
    _an_avg,
    _avg_of,
    _Cond,
    _Design,
    _Link,
    _most,
    _name_columns,
    _names_sql,
    _pick,
    _Table,
    _top_words,
    cat_words,
    fmt_number,
    is_calendar_year,
    mean_point,
    nice_number,
    plural_words,
    q,
    sql_num,
    words,
    year_threshold,
)
from data.generator.schemas import DEFAULT_OUT

DEFAULT_TARGET = 12
VERSIONS = 8  # versions of each query, with different literals and cutoffs, tried in turn
MAX_FAILURES_PER_FAMILY = 12  # stop trying a family after this many slots had no passing version
PEER = "peer"  # the alias of the inner copy of a table in a correlated subquery
MIN_TOP_SPREAD = 50  # an integer column narrower than this ties at the top too often to rank by


# ---------------------------------------------------------------- small helpers


def _key(c: HardCand) -> str:
    return qs._shape_key(c.sql)


def _rankable(n: dict) -> bool:
    """A number column whose top value in a group is rarely tied: a real, or an integer with a wide range."""
    return n["type"] == "real" or (n["max"] - n["min"]) >= MIN_TOP_SPREAD


# Singulars the round-0 noun rule gets wrong: "diagnoses" is "diagnosis", not "diagnose".
SINGULAR_FIXES = {"diagnose": "diagnosis", "analyse": "analysis", "prognose": "prognosis", "hypothese": "hypothesis"}
TIME_UNIT_SINGULAR = {
    "hours": "hour",
    "days": "day",
    "weeks": "week",
    "months": "month",
    "years": "year",
    "minutes": "minute",
    "seconds": "second",
    "nights": "night",
}
_ONE_UNIT = re.compile(r"(?<![\d.,])1 (" + "|".join(TIME_UNIT_SINGULAR) + r")\b")
FLAG_PREFIXES = ("is_", "has_")


def design(schema: dict) -> _Design:
    """The round-0 design, with the singulars in SINGULAR_FIXES put right."""
    d = _Design(schema)
    for t in d.tables:
        head, _, last = t.sing.rpartition(" ")
        if last in SINGULAR_FIXES:
            fixed = f"{head} {SINGULAR_FIXES[last]}".strip()
            if t.prefix == t.sing:
                t.prefix = fixed
            t.sing = fixed
    return d


def _routes(d: _Design, start: _Table, end: _Table) -> int:
    """How many chains of links lead from one table to another, counting every foreign key, a second key to the
    same table included. More than 1 means "the users of a moderation report" could be its reporter or the author
    of its post, so a question that names neither has 2 readings."""
    by_name = {t.name: t for t in d.tables}

    def walk(t: _Table, seen: frozenset[str]) -> int:
        if t is end:
            return 1
        found = 0
        for col in t.role("fk"):
            nxt = by_name[col["references"]["table"]]
            if nxt.name not in seen:
                found += walk(nxt, seen | {nxt.name})
        return found

    return walk(start, frozenset({start.name}))


def _links(d: _Design) -> list[_Link]:
    """Links between 2 different tables that are the only route from the child to the parent.

    A table that points at itself reads too oddly for these questions, and a child that reaches its parent a
    second way (moderation_reports -> users directly, and through posts) makes "users with a report" ambiguous.
    """
    return [link for link in d.links if link.child is not link.parent and _routes(d, link.child, link.parent) == 1]


def _flag_cond(t: _Table, col: dict, rng: random.Random, qualify: bool) -> _Cond:
    """Round 0's flag condition, with a leading 'has' dropped as well as 'is': 'the pets flag', not 'the has pets
    flag'."""
    c = qs._flag_cond(t, col, rng, qualify)
    name = col["name"]
    if not name.startswith("has_"):
        return c
    old, new = qs.flag_words(name), words(name[len("has_") :])
    return _Cond(
        c.sql, c.has.replace(f" {old} flag", f" {new} flag"), c.whose.replace(f" {old} flag", f" {new} flag"), c.columns
    )


def _conds(t: _Table, rng: random.Random, qualify: bool = False, roles=("category", "number", "flag")) -> list[_Cond]:
    builders = {**_COND_BUILDERS, "flag": _flag_cond}
    return [builders[c["role"]](t, c, rng, qualify) for c in t.columns if c["role"] in roles]


def _averaged(n: dict) -> bool:
    """A column that already holds an average (avg_rating), so its AVG would read 'the mean of the average'."""
    return n["name"].split("_")[0] in ("avg", "average", "mean")


def _aggs(n: dict) -> list[str]:
    return [a for a in qs._aggs(n) if not (a == "AVG" and _averaged(n))]


def tidy(question: str) -> str:
    """Small fixes to the round-0 wording: '1 hour', not '1 hours'."""
    return _ONE_UNIT.sub(lambda m: f"1 {TIME_UNIT_SINGULAR[m.group(1)]}", question)


def _poss_of(t: _Table) -> str:
    """'the store's', for 'the store's name'."""
    return f"the {t.sing}'s"


def _same_word(a: dict, b: dict) -> bool:
    """2 columns a model could mix up by name: the same name, or the same last word (home_city and city)."""
    return a["name"] == b["name"] or a["name"].split("_")[-1] == b["name"].split("_")[-1]


def _attribute(t: _Table, col: dict) -> str:
    """A category column's words without its table's prefix, for "the type of their vessel" over "the vessel type
    of their vessel"."""
    w = cat_words(col["name"])
    return w.removeprefix(f"{t.prefix} ") if w.startswith(f"{t.prefix} ") else w


def _qual(t: _Table, col: str) -> str:
    return f"{q(t.name)}.{q(col)}"


def _cutoff_near_mean(n: dict, rng: random.Random) -> int | float:
    """A cutoff for a group average, near the column's expected mean, where group averages sit (as round 0)."""
    if is_calendar_year(n):
        return year_threshold(n, rng.choice((0.4, 0.5, 0.6)))
    return nice_number(mean_point(n) * rng.choice((0.7, 0.85, 1.0, 1.15)), n)


# ---------------------------------------------------------------- 1. top 1 per group


def _top1_per_group(d: _Design, rng: random.Random) -> list[HardCand]:
    """'For each region, which store has the highest revenue?': one row per group, never the global top 1."""
    out = []
    for t in d.tables:
        nums, cats = [n for n in t.role("number") if _rankable(n)], t.role("category")
        if not t.name_cols or not nums:
            continue
        T = q(t.name)
        for cat in cats:
            n, desc = rng.choice(nums), rng.random() < 0.7
            agg, direction = ("MAX", "DESC") if desc else ("MIN", "ASC")
            C, N, cw = q(cat["name"]), q(n["name"]), cat_words(cat["name"])
            best = _most(n, desc, _top_words(desc, rng))
            top = f"{T}.{N} = (SELECT {agg}({PEER}.{N}) FROM {T} AS {PEER} WHERE {PEER}.{C} = {T}.{C})"
            question = _pick(
                rng,
                [
                    f"For each {cw}, which {t.sing} has the {best}? Give the {cw} and {_poss_of(t)} {t.name_word}.",
                    f"Which {t.sing} has the {best} in each {cw}? List each {cw} with that {t.sing}'s {t.name_word}.",
                    f"In every {cw}, find the {t.sing} with the {best}. Give the {cw} and {_poss_of(t)} {t.name_word}.",
                ],
            )
            names = _names_sql(t, True)
            out.append(
                HardCand(
                    "order_limit",
                    "r1_top1_per_group",
                    t.name,
                    f"SELECT {T}.{C}, {names} FROM {T} WHERE {top}",
                    question,
                    [(t.name, cat["name"]), *_name_columns(t), (t.name, n["name"])],
                    nested=True,
                    tie_sql=f"SELECT {T}.{C} FROM {T} WHERE {top}",
                    unique_names=(t.name,),
                    conditions=(top,),
                    mistakes=(
                        f"SELECT {T}.{C}, {names} FROM {T} ORDER BY {T}.{N} {direction} LIMIT 1",  # global top 1
                        f"SELECT {C}, {agg}({N}) FROM {T} GROUP BY {C}",  # the top value, not the row's name
                    ),
                )
            )

    for link in _links(d):
        c, p = link.child, link.parent
        nums = [n for n in c.role("number") if _rankable(n)]
        if not c.name_cols or not p.name_cols or not nums:
            continue
        C, Pt, Fk = q(c.name), q(p.name), q(link.fk)
        n, desc = rng.choice(nums), rng.random() < 0.7
        agg, direction = ("MAX", "DESC") if desc else ("MIN", "ASC")
        N = q(n["name"])
        best = _most(n, desc, _top_words(desc, rng))
        top = f"{C}.{N} = (SELECT {agg}({PEER}.{N}) FROM {C} AS {PEER} WHERE {PEER}.{Fk} = {C}.{Fk})"
        base = f"FROM {C} JOIN {Pt} ON {link.on}"
        pnames, cnames = _names_sql(p, True), _names_sql(c, True)
        question = _pick(
            rng,
            [
                f"For each {p.sing}, which of {p.poss} {c.plural} has the {best}? Give {_poss_of(p)} "
                f"{p.name_word} and {_poss_of(c)} {c.name_word}. Leave out any {p.sing} with no {c.plural}.",
                f"Which {c.sing} has the {best} under each {p.sing}? List each {p.sing}'s {p.name_word} with "
                f"that {c.sing}'s {c.name_word}, leaving out any {p.sing} with no {c.plural}.",
            ],
        )
        out.append(
            HardCand(
                "order_limit",
                "r1_top1_per_group",
                c.name,
                f"SELECT {pnames}, {cnames} {base} WHERE {top}",
                question,
                [*_name_columns(p), *_name_columns(c), (c.name, n["name"])],
                joins=1,
                nested=True,
                tie_sql=f"SELECT {C}.{Fk} FROM {C} WHERE {top}",
                unique_names=(p.name, c.name),
                conditions=(top,),
                mistakes=(
                    f"SELECT {pnames}, {cnames} {base} ORDER BY {C}.{N} {direction} LIMIT 1",
                    f"SELECT {pnames}, {agg}({C}.{N}) {base} GROUP BY {Pt}.{q(p.pk)}",
                ),
            )
        )
    return out


# ---------------------------------------------------------------- 2. group by a parent's attribute


def _parent_mistakes(link: _Link, decoys: list[dict], select_rest: str, where: str = "") -> tuple[str, ...]:
    """The planted mistakes for a query grouped by a parent's column: group by a same-word column of the child,
    by the parent's name, or by the foreign key."""
    c, p = link.child, link.parent
    C, Pt, Fk = q(c.name), q(p.name), q(link.fk)
    out = [
        f"SELECT {_qual(c, x['name'])}, {select_rest} FROM {C}{where} GROUP BY {_qual(c, x['name'])}" for x in decoys
    ]
    if p.name_cols:
        out.append(
            f"SELECT {_names_sql(p, True)}, {select_rest} FROM {C} JOIN {Pt} ON {link.on}{where} "
            f"GROUP BY {Pt}.{q(p.pk)}"
        )
    out.append(f"SELECT {C}.{Fk}, {select_rest} FROM {C}{where} GROUP BY {C}.{Fk}")
    return tuple(out)


def _group_by_parent(d: _Design, rng: random.Random) -> list[HardCand]:
    """'How many trips are there for each city of their station?': group by the parent's column, not a decoy.

    The decoy is a child column with the same name or last word (the child's own city), or the parent's name.
    """
    out = []
    for link in _links(d):
        c, p = link.child, link.parent
        base = f"FROM {q(c.name)} JOIN {q(p.name)} ON {link.on}"
        for cat in p.role("category"):
            decoys = [x for x in c.role("category") if _same_word(x, cat)]
            if not decoys and not p.name_cols:
                continue
            ref, cw, ps, pq = _qual(p, cat["name"]), _attribute(p, cat), p.sing, p.qual(cat)

            decoy_names = {x["name"] for x in decoys}
            cconds = [x for x in _conds(c, rng, qualify=True) if x.columns[0][1] not in decoy_names]
            if cconds:
                cc = rng.choice(cconds)
                question = _pick(
                    rng,
                    [
                        f"Break down the {c.plural} {cc.whose} by {pq}, giving the count for each {pq} that has any.",
                        f"Count the {c.plural} {cc.whose} by the {cw} of the {ps} they belong to. Leave out any "
                        f"{pq} with none.",
                        f"Group the {c.plural} {cc.whose} by their {ps}'s {cw}. How many are in each group?",
                    ],
                )
                where = f" WHERE {cc.sql}"
                out.append(
                    HardCand(
                        "join",
                        "r1_group_by_parent",
                        c.name,
                        f"SELECT {ref}, COUNT(*) {base}{where} GROUP BY {ref}",
                        question,
                        [(p.name, cat["name"]), *cc.columns],
                        joins=1,
                        grouped=True,
                        conditions=(cc.sql,),
                        mistakes=_parent_mistakes(link, decoys, "COUNT(*)", where),
                    )
                )
            nums = c.role("number")
            if nums:
                n = rng.choice(nums)
                agg = rng.choice(_aggs(n))
                aw, expr = _agg_phrase(agg, n, rng), f"{agg}({_qual(c, n['name'])})"
                question = _pick(
                    rng,
                    [
                        f"What is the {aw} of {c.plural} in each {pq} that has any?",
                        f"Grouping {c.plural} by the {cw} of the {ps} they belong to, what is the {aw} in each group?",
                    ],
                )
                out.append(
                    HardCand(
                        "join",
                        "r1_group_by_parent",
                        c.name,
                        f"SELECT {ref}, {expr} {base} GROUP BY {ref}",
                        question,
                        [(p.name, cat["name"]), (c.name, n["name"])],
                        joins=1,
                        grouped=True,
                        mistakes=_parent_mistakes(link, decoys, expr),
                    )
                )
    return out


# ---------------------------------------------------------------- 3. EXISTS and NOT EXISTS


def _exists(d: _Design, rng: random.Random) -> list[HardCand]:
    """'Which stores have any order whose status is 'late'?' and 'Which stores have no order whose ...?'."""
    out = []
    for link in _links(d):
        c, p = link.child, link.parent
        if not p.name_cols:
            continue
        C, Pt, Fk = q(c.name), q(p.name), q(link.fk)
        cconds = _conds(c, rng, qualify=True)
        if not cconds:
            continue
        names, nw, pP, cP = _names_sql(p, True), p.name_words, p.plural, c.plural
        join = f"FROM {Pt} JOIN {C} ON {link.on}"
        cols = [*_name_columns(p)]

        cc = rng.choice(cconds)
        sub = f"EXISTS (SELECT 1 FROM {C} WHERE {C}.{Fk} = {Pt}.{q(p.pk)} AND {cc.sql})"
        any_child = f"EXISTS (SELECT 1 FROM {C} WHERE {C}.{Fk} = {Pt}.{q(p.pk)})"
        question = _pick(
            rng,
            [
                f"Which {pP} have any {cP} {cc.whose}? Give their {nw}.",
                f"List the {nw} of every {p.sing} that has {_a(c.sing)} {cc.whose}.",
                f"Give the {nw} of the {pP} with {_a(c.sing)} {cc.whose}, each {p.sing} once.",
            ],
        )
        out.append(
            HardCand(
                "subquery",
                "r1_exists",
                p.name,
                f"SELECT {names} FROM {Pt} WHERE {sub}",
                question,
                [*cols, *cc.columns],
                nested=True,
                unique_names=(p.name,),
                conditions=(sub, cc.sql),
                mistakes=(
                    f"SELECT {names} FROM {Pt} WHERE {any_child}",  # the condition dropped
                    f"SELECT {names} {join} WHERE {cc.sql}",  # a plain JOIN repeats a parent per matching child
                ),
            )
        )

        cc = rng.choice(cconds)
        sub = f"EXISTS (SELECT 1 FROM {C} WHERE {C}.{Fk} = {Pt}.{q(p.pk)} AND {cc.sql})"
        none = f"NOT {sub}"
        question = _pick(
            rng,
            [
                f"Which {pP} have no {cP} {cc.whose}? Give their {nw}, including any {p.sing} with no {cP} at all.",
                f"List the {nw} of the {pP} without any {c.sing} {cc.whose}, counting {pP} that have no {cP} at all.",
                f"Give the {nw} of every {p.sing} that has no {c.sing} {cc.whose}, including any {p.sing} with "
                f"no {cP} at all.",
            ],
        )
        out.append(
            HardCand(
                "subquery",
                "r1_not_exists",
                p.name,
                f"SELECT {names} FROM {Pt} WHERE {none}",
                question,
                [*cols, *cc.columns],
                nested=True,
                unique_names=(p.name,),
                conditions=(none, cc.sql),
                mistakes=(
                    f"SELECT {names} FROM {Pt} WHERE {sub}",  # the EXISTS version
                    f"SELECT {names} FROM {Pt} WHERE NOT {any_child}",  # no children at all
                    f"SELECT DISTINCT {names} {join} WHERE NOT ({cc.sql})",  # has some child that fails it
                ),
            )
        )
    return out


# ---------------------------------------------------------------- 4. WHERE and HAVING


def _where_and_having(d: _Design, rng: random.Random) -> list[HardCand]:
    """'Which customers have more than 3 orders whose status is 'delivered'?': a row filter and a group filter."""
    out = []
    for t in d.tables:
        T, P = q(t.name), t.plural
        for cat in t.role("category"):
            C, cw = q(cat["name"]), cat_words(cat["name"])
            pw = plural_words(cw)
            rconds = [x for x in _conds(t, rng) if x.columns[0][1] != cat["name"]]
            if not rconds:
                continue
            rc, k = rng.choice(rconds), rng.choice((2, 3, 5, 10))
            having = f"COUNT(*) > {k}"
            question = _pick(
                rng,
                [
                    f"Which {pw} have more than {k} {P} {rc.whose}?",
                    f"Counting only {P} {rc.whose}, which {pw} have more than {k}?",
                    f"Looking only at {P} {rc.whose}, list each {cw} that has more than {k} of those {P}.",
                ],
            )
            out.append(
                HardCand(
                    "group_by",
                    "r1_where_and_having",
                    t.name,
                    f"SELECT {C} FROM {T} WHERE {rc.sql} GROUP BY {C} HAVING {having}",
                    question,
                    [(t.name, cat["name"]), *rc.columns],
                    grouped=True,
                    conditions=(rc.sql, having),
                    mistakes=(
                        f"SELECT {C} FROM {T} GROUP BY {C} HAVING {having}",  # the row filter dropped
                        f"SELECT {C} FROM {T} GROUP BY {C} HAVING {having} AND {rc.sql}",  # filter in HAVING
                    ),
                )
            )

            nums = [n for n in t.role("number") if n["name"] != rc.columns[0][1] and not _averaged(n)]
            if not nums:
                continue
            rc, n = rng.choice(rconds), rng.choice(nums)
            if rc.columns[0][1] == n["name"]:
                continue
            value = _cutoff_near_mean(n, rng)
            nw, said = qs.num_words(n["name"]), fmt_number(value, n)
            above = "after" if is_calendar_year(n) else "above"
            having = f"AVG({q(n['name'])}) > {sql_num(value)}"
            question = _pick(
                rng,
                [
                    f"Among {P} {rc.whose}, which {pw} have {_an_avg(nw)} {above} {said}?",
                    f"Counting only {P} {rc.whose}, for which {pw} is the {_avg_of(nw)} {above} {said}?",
                ],
            )
            out.append(
                HardCand(
                    "group_by",
                    "r1_where_and_having",
                    t.name,
                    f"SELECT {C} FROM {T} WHERE {rc.sql} GROUP BY {C} HAVING {having}",
                    question,
                    [(t.name, cat["name"]), (t.name, n["name"]), *rc.columns],
                    grouped=True,
                    conditions=(rc.sql, having),
                    mistakes=(
                        f"SELECT {C} FROM {T} GROUP BY {C} HAVING {having}",
                        f"SELECT {C} FROM {T} GROUP BY {C} HAVING {having} AND {rc.sql}",
                    ),
                )
            )

    for link in _links(d):
        c, p = link.child, link.parent
        if not p.name_cols:
            continue
        cconds = _conds(c, rng, qualify=True)
        if not cconds:
            continue
        C, Pt = q(c.name), q(p.name)
        cc, k = rng.choice(cconds), rng.choice((2, 3, 4))
        names, having = _names_sql(p, True), f"COUNT(*) > {k}"
        base, group = f"FROM {C} JOIN {Pt} ON {link.on}", f"GROUP BY {Pt}.{q(p.pk)}"
        question = _pick(
            rng,
            [
                f"Which {p.plural} have more than {k} {c.plural} {cc.whose}? Give their {p.name_words}.",
                f"Counting only {c.plural} {cc.whose}, which {p.plural} have more than {k}? Give their {p.name_words}.",
            ],
        )
        out.append(
            HardCand(
                "group_by",
                "r1_where_and_having",
                p.name,
                f"SELECT {names} {base} WHERE {cc.sql} {group} HAVING {having}",
                question,
                [*_name_columns(p), *cc.columns],
                joins=1,
                grouped=True,
                unique_names=(p.name,),
                conditions=(cc.sql, having),
                mistakes=(
                    f"SELECT {names} {base} {group} HAVING {having}",
                    f"SELECT {names} {base} {group} HAVING {having} AND {cc.sql}",
                ),
            )
        )
    return out


# ---------------------------------------------------------------- 5. two-step joins


def _middle_mistake(sql: str, c: _Table, p: _Table, col: str) -> list[str]:
    """The query reading the middle table's same-named column instead of the top table's, when it has one."""
    if col in {x["name"] for x in c.columns if x["role"] not in ("id", "fk")}:
        return [sql.replace(_qual(p, col), _qual(c, col))]
    return []


def _two_step_join(d: _Design, rng: random.Random) -> list[HardCand]:
    """3 tables in a row, grandchild g -> child c -> parent p, grouped or filtered by a column of p.

    The planted mistakes skip the middle table (joining g's key for c straight to p's key, which runs and is
    wrong), read a same-named column of the middle table, or count the middle rows instead of the bottom ones.
    """
    out = []
    links = _links(d)
    for lower in links:
        for upper in links:
            if upper.child is not lower.parent or upper.parent in (lower.child, lower.parent):
                continue
            if _routes(d, lower.child, upper.parent) != 1:  # a second route from the bottom to the top table
                continue
            g, c, p = lower.child, lower.parent, upper.parent
            G, Cm, Pt = q(g.name), q(c.name), q(p.name)
            base = f"FROM {G} JOIN {Cm} ON {lower.on} JOIN {Pt} ON {upper.on}"
            skip = f"FROM {G} JOIN {Pt} ON {G}.{q(lower.fk)} = {Pt}.{q(p.pk)}"

            for cat in p.role("category"):
                ref, pq = _qual(p, cat["name"]), p.qual(cat)
                question = _pick(
                    rng,
                    [
                        f"For each {pq}, how many {g.plural} are linked to {c.plural} of {_a(p.sing)} with that "
                        f"{cat_words(cat['name'])}? Only list {plural_words(pq)} that have some.",
                        f"Count the {g.plural} by the {cat_words(cat['name'])} of the {p.sing} their {c.sing} "
                        f"belongs to. Leave out any {pq} with none.",
                    ],
                )
                sql = f"SELECT {ref}, COUNT(*) {base} GROUP BY {ref}"
                out.append(
                    HardCand(
                        "join",
                        "r1_two_step_join",
                        g.name,
                        sql,
                        question,
                        [(p.name, cat["name"])],
                        joins=2,
                        grouped=True,
                        mistakes=(
                            f"SELECT {ref}, COUNT(*) {skip} GROUP BY {ref}",
                            f"SELECT {Cm}.{q(upper.fk)}, COUNT(*) {base} GROUP BY {Cm}.{q(upper.fk)}",
                            *_middle_mistake(sql, c, p, cat["name"]),
                        ),
                    )
                )

            if p.name_cols:
                names, group = _names_sql(p, True), f"GROUP BY {Pt}.{q(p.pk)}"
                question = _pick(
                    rng,
                    [
                        f"For each {p.sing}, how many {g.plural} are there across all of {p.poss} {c.plural}? "
                        f"Give {_poss_of(p)} {p.name_word} and the count, leaving out any {p.sing} with none.",
                        f"List each {p.sing}'s {p.name_word} with the number of {g.plural} linked to {p.poss} "
                        f"{c.plural}. Leave out any {p.sing} with none.",
                    ],
                )
                out.append(
                    HardCand(
                        "join",
                        "r1_two_step_join",
                        g.name,
                        f"SELECT {names}, COUNT(*) {base} {group}",
                        question,
                        _name_columns(p),
                        joins=2,
                        grouped=True,
                        unique_names=(p.name,),
                        mistakes=(
                            f"SELECT {names}, COUNT(*) {skip} {group}",
                            f"SELECT {names}, COUNT(DISTINCT {Cm}.{q(c.pk)}) {base} {group}",  # counts the middle
                        ),
                    )
                )

            pconds = _conds(p, rng, qualify=True)
            gconds = _conds(g, rng, qualify=True)
            if pconds and gconds:
                gc, pc = rng.choice(gconds), rng.choice(pconds)
                question = _pick(
                    rng,
                    [
                        f"How many {g.plural} {gc.whose} are linked to {c.plural} whose {p.sing} has {pc.has}?",
                        f"Count the {g.plural} that have {gc.has} and whose {c.sing} belongs to {_a(p.sing)} "
                        f"{pc.whose}.",
                    ],
                )
                sql = f"SELECT COUNT(*) {base} WHERE {gc.sql} AND {pc.sql}"
                out.append(
                    HardCand(
                        "join",
                        "r1_two_step_join",
                        g.name,
                        sql,
                        question,
                        [*gc.columns, *pc.columns],
                        joins=2,
                        conditions=(gc.sql, pc.sql),
                        mistakes=(
                            f"SELECT COUNT(*) {skip} WHERE {gc.sql} AND {pc.sql}",
                            *_middle_mistake(sql, c, p, pc.columns[0][1]),
                        ),
                    )
                )
    return out


# ---------------------------------------------------------------- 6. "how many" and "which" twins


def _count_which_twins(d: _Design, rng: random.Random) -> list[tuple[HardCand, HardCand]]:
    """One filter asked 2 ways, "How many ...?" and "Which ...?", so a model must read which one is asked.

    Each half's planted mistake is the other half's query: listing the rows where a count was asked (21 round-0
    failures), or counting where the rows were asked. The parent version also plants a COUNT over a JOIN, which
    counts a parent once per matching child.
    """
    out = []
    for t in d.tables:
        if not t.name_cols:
            continue
        conds = _conds(t, rng)
        if len(conds) < 2:
            continue
        T, P, nw = q(t.name), t.plural, t.name_words
        c1, c2 = rng.sample(conds, 2)
        if c1.columns == c2.columns:
            continue
        where = f"WHERE {c1.sql} AND {c2.sql}"
        count_sql, which_sql = f"SELECT COUNT(*) FROM {T} {where}", f"SELECT {_names_sql(t)} FROM {T} {where}"
        has = f"{c1.has} and {c2.has}"
        count_q, which_q = _pick(
            rng,
            [
                (f"How many {P} have {has}?", f"Which {P} have {has}? Give their {nw}."),
                (f"Count the {P} that have {has}.", f"List the {nw} of the {P} that have {has}."),
            ],
        )
        cols = [*c1.columns, *c2.columns]
        conditions = (c1.sql, c2.sql)
        out.append(
            (
                HardCand(
                    "filter",
                    "r1_twin_count",
                    t.name,
                    count_sql,
                    count_q,
                    cols,
                    conditions=conditions,
                    mistakes=(which_sql,),
                ),
                HardCand(
                    "filter",
                    "r1_twin_which",
                    t.name,
                    which_sql,
                    which_q,
                    [*_name_columns(t), *cols],
                    conditions=conditions,
                    mistakes=(count_sql,),
                ),
            )
        )

    for link in _links(d):
        c, p = link.child, link.parent
        if not p.name_cols:
            continue
        cconds = _conds(c, rng, qualify=True)
        if not cconds:
            continue
        C, Pt, Fk = q(c.name), q(p.name), q(link.fk)
        cc = rng.choice(cconds)
        sub = f"EXISTS (SELECT 1 FROM {C} WHERE {C}.{Fk} = {Pt}.{q(p.pk)} AND {cc.sql})"
        names, nw = _names_sql(p, True), p.name_words
        count_sql, which_sql = f"SELECT COUNT(*) FROM {Pt} WHERE {sub}", f"SELECT {names} FROM {Pt} WHERE {sub}"
        count_q, which_q = _pick(
            rng,
            [
                (
                    f"How many {p.plural} have one or more {c.plural} {cc.whose}?",
                    f"Which {p.plural} have one or more {c.plural} {cc.whose}? Give their {nw}.",
                ),
                (
                    f"Count the {p.plural} with at least one {c.sing} {cc.whose}, each {p.sing} once.",
                    f"List the {nw} of the {p.plural} with at least one {c.sing} {cc.whose}, each {p.sing} once.",
                ),
            ],
        )
        conditions = (sub, cc.sql)
        out.append(
            (
                HardCand(
                    "subquery",
                    "r1_twin_count",
                    p.name,
                    count_sql,
                    count_q,
                    [*cc.columns],
                    nested=True,
                    conditions=conditions,
                    mistakes=(which_sql, f"SELECT COUNT(*) FROM {Pt} JOIN {C} ON {link.on} WHERE {cc.sql}"),
                ),
                HardCand(
                    "subquery",
                    "r1_twin_which",
                    p.name,
                    which_sql,
                    which_q,
                    [*_name_columns(p), *cc.columns],
                    nested=True,
                    unique_names=(p.name,),
                    conditions=conditions,
                    mistakes=(count_sql,),
                ),
            )
        )
    return out


# ---------------------------------------------------------------- the entry point

FAMILIES = {
    "r1_top1_per_group": _top1_per_group,
    "r1_group_by_parent": _group_by_parent,
    "r1_exists": _exists,  # writes both r1_exists and r1_not_exists
    "r1_where_and_having": _where_and_having,
    "r1_two_step_join": _two_step_join,
    "r1_count_which_twins": _count_which_twins,
}
FAMILY_OF_TEMPLATE = {
    "r1_top1_per_group": "r1_top1_per_group",
    "r1_group_by_parent": "r1_group_by_parent",
    "r1_exists": "r1_exists",
    "r1_not_exists": "r1_not_exists",
    "r1_where_and_having": "r1_where_and_having",
    "r1_two_step_join": "r1_two_step_join",
    "r1_twin_count": "r1_count_which_twins",
    "r1_twin_which": "r1_count_which_twins",
}
# The pools the generator takes turns between; r1_exists and r1_not_exists get a turn each.
POOLS = (
    "r1_top1_per_group",
    "r1_group_by_parent",
    "r1_exists",
    "r1_not_exists",
    "r1_where_and_having",
    "r1_two_step_join",
    "r1_count_which_twins",
)

NO_POSSESSIVE = {"r1_group_by_parent", "r1_two_step_join"}
Item = tuple[HardCand, ...]  # 1 candidate, or a (count, which) pair of twins


def _items(builder, d: _Design, rng: random.Random) -> list[Item]:
    return [x if isinstance(x, tuple) else (x,) for x in builder(d, rng)]


def _slots(d: _Design, schema_id: str, seed: int) -> dict[str, list[list[Item]]]:
    """Items per pool, each slot holding up to VERSIONS versions of one query with different literals."""
    tables = {t.name: t for t in d.tables}
    slots: dict[str, dict[tuple, list[Item]]] = {pool: {} for pool in POOLS}
    for k in range(VERSIONS):
        rng = random.Random(f"{seed}:{schema_id}:r1_answerable:{k}")
        for builder in FAMILIES.values():
            for item in _items(builder, d, rng):
                for c in item:
                    c.question = tidy(c.question)
                # Twins keep their matched wording; "How many of our X whose ... are there for each Y" reads badly.
                if len(item) == 1 and item[0].template not in NO_POSSESSIVE:
                    item[0].question = qs._possessive(item[0], tables)
                pool = FAMILY_OF_TEMPLATE[item[0].template]
                key = tuple((c.template, _key(c)) for c in item)
                versions = slots[pool].setdefault(key, [])
                if all(v[0].sql != item[0].sql for v in versions):
                    versions.append(item)
    return {pool: list(by_key.values()) for pool, by_key in slots.items()}


def _spread(slots: list[list[Item]], rng: random.Random) -> list[list[Item]]:
    """Shuffle, then interleave by template so one pattern does not crowd out the rest of its pool."""
    rng.shuffle(slots)
    groups: dict[str, list[list[Item]]] = {}
    for slot in slots:
        groups.setdefault(slot[0][0].template + str(slot[0][0].joins), []).append(slot)
    order = list(groups)
    rng.shuffle(order)
    out = []
    while any(groups.values()):
        for key in order:
            if groups[key]:
                out.append(groups[key].pop(0))
    out = [[item for item in slot if not any(qs._SUMS_A_LIMIT.search(c.sql) for c in item)] for slot in out]
    return [slot for slot in out if slot]


def _run(
    schema: dict,
    paths: list[Path],
    seed: int,
    target: int,
    exclude_sql: set[str] | frozenset,
    exclude_questions: set[str] | frozenset,
) -> tuple[list[dict], Counter, dict[str, Counter]]:
    rng = random.Random(f"{seed}:{schema['schema_id']}:r1_answerable")
    d = design(schema)
    tables = {t.name: t for t in d.tables}
    slots = _slots(d, schema["schema_id"], seed)
    pools = {pool: _spread(slots[pool], rng) for pool in POOLS}
    order = list(POOLS)
    rng.shuffle(order)

    kept: list[tuple[Item, list[list[int]]]] = []
    size = 0
    seen_sql, seen_question = set(exclude_sql), set(exclude_questions)
    failures, outcomes = Counter(), Counter()
    by_pool: dict[str, Counter] = {pool: Counter() for pool in POOLS}
    unique: dict[str, bool] = {}

    def open_(pool: str) -> bool:
        if not pools[pool] or failures[pool] >= MAX_FAILURES_PER_FAMILY:
            return False
        return size + len(pools[pool][0][0]) <= target

    while size < target and any(open_(pool) for pool in order):
        for pool in order:
            while size < target and open_(pool):
                found = None
                for item in pools[pool].pop(0):
                    if any(c.sql in seen_sql or c.question in seen_question for c in item):
                        continue
                    counts_all = []
                    for c in item:
                        counts, outcome = hc.check(c, paths, tables, unique)
                        outcomes[outcome] += 1
                        by_pool[pool][outcome] += 1
                        if counts is None:
                            break
                        counts_all.append(counts)
                    if len(counts_all) == len(item):
                        found = (item, counts_all)
                        break
                if found is None:
                    failures[pool] += 1
                    continue
                for c in found[0]:
                    seen_sql.add(c.sql)
                    seen_question.add(c.question)
                kept.append(found)
                size += len(found[0])
                break

    records, number = [], 1
    for item, counts_all in kept:
        ids = [f"{schema['schema_id']}__{hc.ID_PREFIX}a{number + i:03d}" for i in range(len(item))]
        for i, (c, counts) in enumerate(zip(item, counts_all, strict=True)):
            twin = ids[1 - i] if len(item) == 2 else None
            records.append(hc.answerable_record(schema, number + i, c, counts, twin))
        number += len(item)
    return records, outcomes, by_pool


def generate(
    schema: dict,
    paths: list[Path],
    seed: int = 0,
    target: int = DEFAULT_TARGET,
    exclude_sql: set[str] = frozenset(),
    exclude_questions: set[str] = frozenset(),
) -> tuple[list[dict], Counter]:
    """Up to `target` round-1 answerable records for one design, and a count of every version tried by outcome.

    I take turns between the families, so none crowds out the rest; within a family each slot tries its versions
    in turn through hard_common.check. Twins count as 2 records and are kept or dropped together, each pointing at
    the other through `twin_question_id`. Anything whose SQL is in `exclude_sql` or whose question is in
    `exclude_questions` is skipped. The same seed always gives the same records.
    """
    records, outcomes, _ = _run(schema, paths, seed, target, exclude_sql, exclude_questions)
    return records, outcomes


# ---------------------------------------------------------------- grading copies 6 to 20

# The top-1-per-group condition at the end of a gold query: "<T>.<N> = (SELECT MAX(peer.<N>) FROM <T> AS peer
# WHERE peer.<K> = <T>.<K>)", where K is the category column or the foreign key that defines a group.
_TOP_PER_GROUP = re.compile(
    rf" WHERE ((\S+)\.\S+ = \(SELECT (?:MAX|MIN)\({PEER}\.\S+\) FROM \S+ AS {PEER} WHERE {PEER}\.(\S+) = \S+\))$"
)


def extra_copy_ok(record: dict, path: Path) -> bool:
    """False if the record's gold has a tie at the top of some group on this copy, so "which row has the highest"
    has 2 right answers there; True for every other copy and for every template but r1_top1_per_group.

    hard_common.check rules ties out on copies 1 to 5; grading also uses copies 6 to 20 (eval_copies), whose own
    tie check covers only LIMIT and single-row answers.
    """
    if not record["template"].endswith("/r1_top1_per_group"):
        return True
    m = _TOP_PER_GROUP.search(record["gold_sql"])
    if not m:
        raise ValueError(f"{record['question_id']}: no top-per-group condition in {record['gold_sql']!r}")
    top, table, key = m.groups()
    r = qs.run_readonly(path, f"SELECT {table}.{key} FROM {table} WHERE {top}")
    if r.status != "ok":
        return False
    groups = [row[0] for row in r.rows]
    return len(groups) == len(set(groups))


# ---------------------------------------------------------------- summary run


def family(record: dict) -> str:
    """The family a record came from, read from its template."""
    return FAMILY_OF_TEMPLATE[record["template"].split("/", 1)[1]]


def _one(args: tuple[str, int, int]) -> tuple[str, list[dict], dict[str, Counter]]:
    folder, seed, target = args
    schema = json.loads((Path(folder) / "schema.json").read_text(encoding="utf-8"))
    records, _, by_pool = _run(schema, copy_paths(Path(folder)), seed, target, frozenset(), frozenset())
    return schema["schema_id"], records, by_pool


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write round-1 answerable questions and print the yield per family.")
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT, help="folder holding the designs")
    parser.add_argument("--designs", type=int, default=40, help="designs to sample, spread evenly over the list")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--show", type=int, default=0, help="print this many example records per family")
    parser.add_argument("--out", type=Path, help="optional JSONL file for the records")
    args = parser.parse_args(argv)

    folders = [
        f.parent for f in sorted(args.root.glob("*/schema.json")) if all(p.exists() for p in copy_paths(f.parent))
    ]
    step = max(1, len(folders) // args.designs) if args.designs else 1
    folders = folders[::step][: args.designs or None]
    jobs = [(str(f), args.seed, args.target) for f in folders]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, jobs))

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
                f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
