"""Write answerable questions for each design, SQL first (plan step 1.4).

For one design I build candidate gold queries from templates that cover 7 shapes,
then write the English question from the query, not the other way round. The
English comes from fixed phrasings in version 0; version 1 will paraphrase it
with an LLM.

Shapes and difficulty
---------------------
    filter       rows matching a category value, a numeric threshold, or a flag
    aggregate    SUM, AVG, MIN, MAX, or COUNT(DISTINCT) over one table
    group_by     an aggregate per category value, optionally with HAVING
    join         a child table joined to its parent (or grandparent)
    order_limit  the top or bottom N rows, or groups, by a number or a count
    subquery     comparisons against an average or a maximum, IN, and NOT IN
    date_range   rows within a year, between 2 dates, or before or after a date

Difficulty follows the query, not the shape: easy is one table with a filter or
an aggregate; medium is a GROUP BY, ORDER BY ... LIMIT, date range, or one join;
hard is a subquery, a join plus a GROUP BY, or 2 or more joins.

Literal values come from the schema, never from one copy: category values from
the column's `values`, numeric thresholds from inside [min, max] (on a log scale
when the range is wide, as fill.py draws it), and dates from inside the column's
range. So every question means the same thing on every copy. A calendar-year
number column (founded_year) gets a round year as its cutoff: a century, decade,
or 5-year mark, and never one before 1000 when the range starts earlier.

Validation
----------
A candidate is kept only if it runs without error on all 5 copies and returns at
least 1 row on each, and its answer is not a single row of NULL or 0 (a COUNT
that finds nothing). On top of that:

- ORDER BY ... LIMIT N must return exactly N rows on every copy, with no tie
  among the top N+1 values. That is stricter than "no tie at the cutoff": it
  also fixes the row order inside the top N.
- "Which X has the highest Y?" must find exactly 1 row on every copy.
- A query that reports a parent by name after a join or an IN must have names
  that are unique in that table on every copy, so the names identify the rows.
- Every condition must matter: dropping any one WHERE predicate or HAVING clause
  must change the answer on at least 2 of the 5 copies. Otherwise a model that
  ignored the condition would be scored correct.
- The answer must differ between copies: a query that gives the same answer on
  all 5 copies is dropped, since a model that guessed that constant would pass.
- Every boundary must matter: moving any one boundary by one step (`>` to `>=`,
  `<` to `<=`, or the reverse, on a column or a COUNT(*), and either end of a
  BETWEEN made exclusive) must change the answer on at least 1 copy. fill.py
  plants the round cutoffs questions use, and puts dates on January 1 and
  December 31, where every date cutoff and window starts or ends, so such rows
  exist. COUNT(*) > k has no planted rows: a group of exactly k rows happens or
  it doesn't, and the question is dropped when it doesn't. Averages compared with a
  cutoff, and comparisons with a subquery, are exempt: an average rarely lands
  exactly on a round cutoff and no planted row can put it there, so requiring
  it would drop most such questions (results/answer_audit.md states the gap).

Each template is drawn several times with fresh literals and cutoffs; a query
whose first version fails a check tries its next version before it is dropped.

`columns_used` lists every non-key column the gold query reads; step 1.5 hides
one of them to make an unanswerable question.

Usage, from the repo root, prints a summary over every design with copies:

    uv run python -m data.generator.questions
"""

from __future__ import annotations

import argparse
import calendar
import datetime
import json
import math
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from data.generator.copies import copy_paths, run_on_copies, run_readonly
from data.generator.schemas import DEFAULT_OUT

SHAPES = ("filter", "aggregate", "group_by", "join", "order_limit", "subquery", "date_range")
DEFAULT_TARGET = 20
MAX_FAILURES_PER_SHAPE = 30  # stop trying a shape after this many queries had no passing version
VERSIONS = 6  # versions of each query, with different literals, tried in turn
MIN_COPIES_CHANGED = 2  # dropping any condition must change the answer on at least this many copies

# Every SQLite keyword; an identifier that matches one is double-quoted.
SQLITE_KEYWORDS = set(
    """abort action add after all alter always analyze and as asc attach autoincrement before begin between by
    cascade case cast check collate column commit conflict constraint create cross current current_date current_time
    current_timestamp database default deferrable deferred delete desc detach distinct do drop each else end escape
    except exclude exclusive exists explain fail filter first following for foreign from full generated glob group
    groups having if ignore immediate in index indexed initially inner insert instead intersect into is isnull join
    key last left like limit match materialized natural no not nothing notnull null nulls of offset on or order others
    outer over partition plan pragma preceding primary query raise range recursive references regexp reindex release
    rename replace restrict returning right rollback row rows savepoint select set table temp temporary then ties to
    transaction trigger unbounded union unique update using vacuum values view virtual when where window with
    without""".split()
)
PLAIN_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")

# ---------------------------------------------------------------- English helpers

# Abbreviations spelled out or capitalized wherever they appear in a name.
TOKEN_WORDS = {
    "avg": "average",
    "num": "number of",
    "qty": "quantity",
    "pct": "%",
    "usd": "USD",
    "ml": "ML",
    "teu": "TEU",
    "sku": "SKU",
    "skus": "SKUs",
    "atm": "ATM",
    "atms": "ATMs",
    "lp": "LP",
    "lps": "LPs",
    "gl": "GL",
    "rd": "R&D",
    "pt": "PT",
    "vc": "VC",
    "rv": "RV",
    "ceo": "CEO",
    "fda": "FDA",
    "iata": "IATA",
    "msrp": "MSRP",
    "fico": "FICO",
    "apr": "APR",
    "apy": "APY",
    "aum": "AUM",
    "nav": "NAV",
    "tvl": "TVL",
    "mvp": "MVP",
    "qc": "QC",
    "hq": "HQ",
    "co2": "CO2",
    "nox": "NOx",
    "ph": "pH",
    "bsl": "BSL",
    "adl": "ADL",
    "gcs": "GCS",
    "cdl": "CDL",
    "ppa": "PPA",
    "qdia": "QDIA",
    "eu": "EU",
    "inci": "INCI",
    "bpm": "BPM",
    "dbh": "DBH",
    "xray": "X-ray",
    "xrays": "X-rays",
    "id": "ID",
    "bims": "BIMS",
    "gps": "GPS",
    "xp": "XP",
    "bp": "BP",
    "po": "PO",
    "char": "character",
    "chars": "characters",
    "max": "maximum",
    "min": "minimum",
}
# A unit at the end of a column name goes in brackets: cost_usd -> "cost (USD)".
UNITS = {
    "usd": "USD",
    "musd": "million USD",
    "millions": "millions",
    "billions": "billions",
    "thousands": "thousands",
    "pct": "%",
    "km": "km",
    "km2": "square km",
    "m": "meters",
    "m3": "cubic meters",
    "cm": "cm",
    "mm": "mm",
    "kg": "kg",
    "g": "grams",
    "mg": "mg",
    "lb": "lb",
    "ha": "hectares",
    "mw": "MW",
    "mwh": "MWh",
    "kwh": "kWh",
    "kv": "kV",
    "gb": "GB",
    "bpd": "barrels per day",
    "psi": "psi",
    "hpa": "hPa",
    "kmh": "km/h",
    "ppm": "ppm",
    "ppt": "ppt",
    "psu": "PSU",
    "teu": "TEU",
    "min": "minutes",
    "c": "degrees C",
    "sqft": "square feet",
    "t": "tonnes",
    "l": "liters",
}
COMPOUND_UNITS = {"mg_l": "mg/L", "t_ha": "t/ha"}
# Table names whose last word is not a plural count noun.
MEMBER_NOUNS = {"staff", "crew"}
SAME_PLURAL = {"aircraft", "series", "species", "personnel"}
IRREGULAR_SINGULAR = {"errata": "erratum", "skus": "SKU", "atms": "ATM", "lps": "LP", "xrays": "X-ray"}
# Columns a SUM would be meaningless for: rates, scores, positions, calendar years.
NO_SUM_TOKENS = {
    "year",
    "rate",
    "pct",
    "rating",
    "score",
    "age",
    "position",
    "rank",
    "grade",
    "ratio",
    "percent",
    "temperature",
    "temp",
    "ph",
    "latitude",
    "longitude",
    "bpm",
    "stars",
    "elevation",
    "altitude",
    "c",
    # Snapshot prices and per-unit figures: a total of open, high, or per-litre prices means nothing.
    "open",
    "close",
    "high",
    "low",
    "per",
}
# A total of per-row limits or averages (SUM(max_guests), SUM(avg_engaged_seconds)) has no clear meaning
# either. _spread drops such queries after they are drawn and shuffled, rather than leaving SUM out of the
# draw, so every other query keeps its draws.
_SUMS_A_LIMIT = re.compile(r"\bSUM\((?:[\w\"]+\.)?\"?(?:max|min|maximum|minimum|avg|average|mean)_")

ABOVE = ("above", "over", "greater than")
BELOW = ("below", "under", "less than")
AGG_WORDS = {
    "SUM": ("total",),
    "AVG": ("average",),
    "MIN": ("lowest", "minimum", "smallest"),
    "MAX": ("highest", "maximum", "largest"),
}


def _plain(tokens: list[str]) -> str:
    return " ".join(TOKEN_WORDS.get(t, t) for t in tokens)


def words(name: str) -> str:
    """A column or table name in plain words, with a trailing unit in brackets."""
    for suffix, unit in COMPOUND_UNITS.items():
        if name.endswith("_" + suffix):
            return f"{_plain(name[: -len(suffix) - 1].split('_'))} ({unit})"
    tokens = name.split("_")
    if len(tokens) > 1 and tokens[-1] in UNITS:
        return f"{_plain(tokens[:-1])} ({UNITS[tokens[-1]]})"
    return _plain(tokens)


def flag_words(name: str) -> str:
    """A flag's name for 'the ... flag': is_verified -> 'verified'."""
    return words(name[3:] if name.startswith("is_") else name)


# Date columns no rule names well.
DATE_PHRASES = {
    "since_date": "start date",
    "ships_by": "ship-by date",
    "week_ending": "week-ending date",
    "valid_from": "valid-from date",
    "account_created": "account creation date",
    "profile_created": "profile creation date",
    "account_opened": "account opening date",
}
# Irregular participles; any other word ending in -ed counts as one too.
PARTICIPLES = {
    "held",
    "built",
    "made",
    "sold",
    "paid",
    "given",
    "sent",
    "won",
    "lost",
    "seen",
    "spent",
    "kept",
    "found",
    "grown",
    "known",
    "shown",
    "taken",
    "driven",
    "spoken",
    "dealt",
    "run",
}
NOT_PARTICIPLES = {"speed", "feed", "seed", "need", "breed", "shed", "hundred"}


def _is_participle(word: str) -> bool:
    return word in PARTICIPLES or (word.endswith("ed") and len(word) > 3 and word not in NOT_PARTICIPLES)


def date_words(name: str) -> str:
    """A date column's name as a noun: sent_on -> 'sent date', first_published -> 'first published date',
    offered_since -> 'first offered date', customer_since -> 'customer start date'."""
    if name in DATE_PHRASES:
        return DATE_PHRASES[name]
    tokens = name.split("_")
    if tokens[0] == "date" or tokens[-1] in ("date", "day", "week", "month"):
        return words(name)
    if len(tokens) > 1 and tokens[-1] in ("on", "at"):
        return _plain(tokens[:-1]) + " date"
    if len(tokens) > 1 and tokens[-1] == "since":
        stem = tokens[:-1]
        if _is_participle(stem[-1]) or stem[-1] == "active":
            return f"first {_plain(stem)} date"
        return f"{_plain(stem)} start date"
    return words(name) + " date"


# Category columns whose plain name is not a noun one can count: "for each management" reads badly.
CATEGORY_PHRASES = {
    "management": "management type",
    "managed_by": "managing body",
    "ownership": "ownership type",
    "governance": "governance model",
    "accommodation": "accommodation type",
    "fulfillment": "fulfillment method",
    "monetization": "monetization model",
    "telemetry": "telemetry type",
    "consensus": "consensus mechanism",
    "contribution": "contribution type",
    "eligibility": "eligibility group",
    "capability": "capability level",
    "attendance": "attendance status",
    "nature": "complaint type",
    "duties": "duty",
    "measures": "measured variable",
    "terms": "payment term",
    "feedback": "feedback rating",
    "buy_or_sell": "trade side",
    "debit_or_credit": "entry side",
    "work_performed": "work type",
    "rated_by": "rater",
    "reported_by": "caller type",
    "paid_with": "payment method",
    "how_heard": "referral source",
}


def cat_words(name: str) -> str:
    """A category column as a noun one can count: management -> 'management type', paid_with -> 'payment method'."""
    return CATEGORY_PHRASES.get(name) or words(name)


def plural_words(phrase: str) -> str:
    """Pluralize the head noun: 'facility type' -> 'facility types', 'status' -> 'statuses',
    'line of business' -> 'lines of business'. A phrase that already reads as plural ('duties',
    'pet species') stays as it is."""
    for joiner in (" of ", " ("):
        head, found, tail = phrase.partition(joiner)
        if found and head:
            return plural_words(head) + found + tail
    head, _, last = phrase.rpartition(" ")
    if last in SAME_PLURAL or _reads_plural(last):
        return phrase
    if last.endswith("is"):
        last = last[:-2] + "es"  # diagnosis -> diagnoses
    elif last.endswith(("s", "x", "ch", "sh")):
        last += "es"
    elif last.endswith("y") and len(last) > 1 and last[-2] not in "aeiou":
        last = last[:-1] + "ies"
    else:
        last += "s"
    return f"{head} {last}" if head else last


def singular_word(word: str) -> str:
    if word in IRREGULAR_SINGULAR:
        return IRREGULAR_SINGULAR[word]
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def article(phrase: str) -> str:
    """'a' or 'an' for a phrase, by its sound."""
    low = phrase.lower()
    if low.startswith(("uni", "use", "usu", "eu", "one", "ur")):
        return "a"
    if low.startswith(("hour", "honor", "honest")) or low[:1] in "aeiou":
        return "an"
    return "a"


def _a(phrase: str) -> str:
    return f"{article(phrase)} {phrase}"


def _reads_plural(phrase: str) -> bool:
    """True when a column phrase reads as plural ('vesting years', 'page views'), not 'number of tracks'."""
    core = phrase.split(" (")[0]
    for joiner in (" of ", " per ", " in "):
        core = core.split(joiner)[0]
    last = core.split(" ")[-1]
    return (
        last.endswith("s")
        and not last.endswith(("ss", "us", "is"))
        and last not in {"news", "gas", "series", "species"}
    )


def _is(phrase: str) -> str:
    return "are" if _reads_plural(phrase) else "is"


def _some(phrase: str) -> str:
    """'a capacity' but 'page views': a plural column phrase takes no article."""
    return phrase if _reads_plural(phrase) else _a(phrase)


# ---------------------------------------------------------------- number columns as noun phrases
#
# A number column's name is rarely a noun phrase on its own: "whose vehicles affected is above 1,000,000"
# and "the largest square feet" are what pasting the name in gives. _num names each column with a noun
# phrase ("number of vehicles affected"), and, for a count, the plural it counts ("vehicles affected"),
# so a question can say "with more than 1,000,000 vehicles affected" and "the most pages". It also sorts
# the column into a kind that picks its superlatives: "earliest" and "latest" for a calendar year,
# "highest" and "lowest" (never "largest") for a score, rating, rate, or price.

# A time unit that ends a name, after a stem that says what is timed: age_years -> "age (years)",
# dwell_hours -> "dwell time (hours)", contract_months -> "contract length (months)". Any other stem
# makes a plural to count: flight_hours -> "flight hours".
TIME_UNITS = {"years", "months", "weeks", "days", "hours", "minutes", "seconds"}
DURATION_STEMS = {
    "age",
    "duration",
    "term",
    "length",
    "time",
    "runtime",
    "downtime",
    "playtime",
    "uptime",
    "period",
    "delay",
    "stay",
    "interval",
}
TIMED_STEMS = {
    "dwell",
    "response",
    "resolution",
    "transit",
    "handling",
    "read",
    "engaged",
    "review",
    "onset",
    "lead",
    "processing",
    "offload",
    "transport",
    "travel",
    "anesthesia",
    "chair",
}
LENGTH_STEMS = {"contract", "deal", "license", "scene", "set"}
# Units that end a number column's name, beyond UNITS: quantity_bushels -> "quantity (bushels)".
NUMBER_UNITS = {
    "tonnes": "tonnes",
    "tons": "tons",
    "bushels": "bushels",
    "barrels": "barrels",
    "bbl": "barrels",
    "liters": "liters",
    "meters": "meters",
    "miles": "miles",
    "percent": "%",
    "mcf": "thousand cubic feet",
    "mmcfd": "million cubic feet per day",
}
# Units that scale a count rather than measure it: reads_millions -> "number of reads (millions)".
SCALE_UNITS = {"millions", "billions", "thousands"}
# The unit after "per", in the singular: price_per_m3 -> "price per cubic meter".
PER_UNITS = {"m3": "cubic meter", "ha": "hectare", "mwh": "MWh", "kwh": "kWh", "km": "km", "kg": "kg", "t": "tonne"}
# Number columns no rule names well.
NUMBER_PHRASES = {
    "square_feet": "floor area (square feet)",
    "area_hectares": "area (hectares)",
    "stand_hectares": "stand area (hectares)",
    "lot_acres": "lot size (acres)",
    "lot_size_acres": "lot size (acres)",
    "tonnes": "weight (tonnes)",
    "liters": "volume (liters)",
    "capacity_pallets": "capacity (pallets)",
    "capacity_units": "capacity (units)",
    "capacity_m3_per_year": "capacity (cubic meters per year)",
    "cars_per_day_capacity": "daily car capacity",
    "carbon_tonnes_per_ha": "carbon (tonnes per hectare)",
    "yield_bu_per_acre": "yield (bushels per acre)",
    "liters_per_person_day": "liters per person per day",
    "contract_price_mwh": "contract price (per MWh)",
    "stumpage_price_m3": "stumpage price (per cubic meter)",
    "experience_years": "years of experience",
    "years_experience": "years of experience",
    "vesting_years": "vesting period (years)",
    "days_supply": "days of supply",
    "payment_terms_days": "payment terms (days)",
    "terms_days": "payment terms (days)",
    "typical_minutes": "typical duration (minutes)",
    "on_scene_minutes": "time on scene (minutes)",
    "findings_critical": "critical findings",
    "findings_total": "total findings",
    "deposits_total": "total deposits",
    "votes_for": "votes in favor",
    "opens_share": "share of opens",
    "lifetime_km": "lifetime distance (km)",
    "route_km": "route length (km)",
    "travel_km": "travel distance (km)",
    "truck_km": "truck distance (km)",
    "nameplate_mw": "nameplate capacity (MW)",
    "precip_mm": "precipitation (mm)",
    "som_pct": "soil organic matter (%)",
    "conversion_pct": "conversion rate (%)",
    "defect_pct": "defect rate (%)",
    "deferral_pct": "deferral rate (%)",
    "survival_pct": "survival rate (%)",
    "withholding_pct": "withholding rate (%)",
    "gross_tons": "gross weight (tons)",
    "gross_tonnes": "gross weight (tonnes)",
    "net_tons": "net weight (tons)",
    "trailing_tons": "trailing weight (tons)",
    "lading_tons": "lading weight (tons)",
    "route_miles": "route length (miles)",
    "network_miles": "network length (miles)",
    "km_covered": "distance covered (km)",
    "lost_mwh": "energy lost (MWh)",
    "storage_celsius": "storage temperature (degrees C)",
    "harvested_m3": "volume harvested (cubic meters)",
    "recovered_bbl": "volume recovered (barrels)",
    "recovered_tonnes": "amount recovered (tonnes)",
    "raised_millions": "amount raised (millions)",
    "distributed_millions": "amount distributed (millions)",
    "committed_millions": "amount committed (millions)",
    "pre_money_millions": "pre-money valuation (millions)",
    "refunded": "amount refunded",
    "buyout_clause": "buyout clause amount",
    "close_usd": "closing price (USD)",
    "best_of": "series length (best of)",
    "expires_year": "expiry year",
    "on_time_pct": "on-time rate (%)",
    "on_time_rate": "on-time rate",
    "on_time_score": "on-time score",
}
# Plurals without a final s, and words ending in s that are not plurals.
IRREGULAR_PLURALS = {"people", "lice", "fish", "children", "personnel"}
NOT_PLURAL = {"gas", "news", "series", "species", "gross", "its", "chassis"}
# Plurals that name an amount, not things to count: "gross earnings", never "number of gross earnings".
MASS_PLURALS = {
    "earnings",
    "sales",
    "receipts",
    "winnings",
    "proceeds",
    "savings",
    "expenses",
    "deposits",
    "assets",
    "losses",
    "concessions",
    "costs",
    "damages",
    "dues",
    "tips",
    "funds",
    "revenues",
    "wages",
    "fees",
    "charges",
    "payments",
}
# What may follow a counted plural: "cars on hand", "votes against", "bikes available".
COUNT_PREPOSITIONS = {"on", "in", "at", "per", "for", "against", "since", "of", "to", "from", "out", "en", "under"}
COUNT_TAILS = {"available", "online", "offline", "down", "out", "empty", "valid", "running", "late", "remaining"}
# A prefix kept in front of "number of": "total number of acres", "average number of daily boardings".
COUNT_PREFIXES = ("total ", "average ", "mean ", "typical ", "maximum ", "minimum ", "peak ")
# Measures that read "highest" and "lowest", never "largest" and "smallest".
LEVEL_TOKENS = {
    "score",
    "rating",
    "rate",
    "pct",
    "percent",
    "ratio",
    "grade",
    "level",
    "price",
    "cost",
    "fee",
    "fare",
    "salary",
    "wage",
    "income",
    "rent",
    "temperature",
    "temp",
    "c",
    "apr",
    "apy",
    "age",
    "speed",
    "pressure",
    "ph",
    "bpm",
    "tempo",
    "pulse",
    "systolic",
    "index",
    "yield",
    "margin",
    "return",
    "multiplier",
    "concentration",
    "salinity",
    "density",
    "humidity",
    "moisture",
    "sentiment",
    "cleanliness",
    "quality",
    "ppm",
    "ppt",
    "psu",
    "elevation",
    "altitude",
    "voltage",
    "kv",
    "nav",
}
# Head nouns that take a plural after "the 5 borrowers with the highest ...": "FICO scores", but never
# "attendances" or "cleanlinesses".
PLURAL_HEADS = {
    "score",
    "rating",
    "rate",
    "price",
    "fee",
    "fare",
    "cost",
    "salary",
    "wage",
    "income",
    "value",
    "amount",
    "budget",
    "balance",
    "capacity",
    "premium",
    "ratio",
    "grade",
    "temperature",
    "size",
    "area",
    "weight",
    "length",
    "depth",
    "distance",
    "height",
    "speed",
    "age",
    "delay",
    "time",
    "duration",
    "term",
    "payment",
    "charge",
    "bonus",
    "count",
    "total",
    "population",
    "valuation",
    "commission",
    "deposit",
    "loss",
}
# The comparison word for a count, by the word the cutoff was drawn with: "more than 800 pages".
COUNT_COMPARE = {
    "above": "more than",
    "over": "over",
    "greater than": "more than",
    "below": "fewer than",
    "under": "under",
    "less than": "fewer than",
}


@dataclass(frozen=True)
class _Num:
    noun: str  # "number of pages", "FICO score", "year founded"
    count: str | None  # "pages", for "more than 800 pages" and "the most pages"; None for a measure
    kind: str  # "count", "year" (earliest, latest), "level" (highest, lowest), or "size" (also largest, smallest)
    scale: str = ""  # "million " for reads_millions: "more than 60 million reads"


def _number_phrase(name: str) -> str:
    """A number column's name in plain words, before it is sorted into a count or a measure."""
    if name in NUMBER_PHRASES:
        return NUMBER_PHRASES[name]
    t = name.split("_")
    if len(t) > 2 and t[-2] == "per" and t[-1] in PER_UNITS:
        return f"{_plain(t[:-1])} {PER_UNITS[t[-1]]}"
    if len(t) > 1 and t[0] == "percent":
        return "percentage " + _plain(t[1:])
    if len(t) > 1 and t[-1] == "year" and _is_participle(t[-2]):
        return "year " + _plain(t[:-1])  # founded_year -> "year founded"
    if len(t) > 1 and t[-1] in TIME_UNITS:
        stem, unit = t[:-1], t[-1]
        if stem[-1] in DURATION_STEMS:
            return f"{_plain(stem)} ({unit})"
        if stem[-1] in TIMED_STEMS:
            return f"{_plain(stem)} time ({unit})"
        if stem[-1] in LENGTH_STEMS:
            return f"{_plain(stem)} length ({unit})"
    if len(t) > 1 and t[0] in TIME_UNITS:
        if t[1] in ("to", "from", "en"):
            return f"time {_plain(t[1:])} ({t[0]})"  # days_to_decision -> "time to decision (days)"
        if t[1:] == ["late"]:
            return f"delay ({t[0]})"
    if len(t) > 1 and t[-1] in NUMBER_UNITS:
        return f"{_plain(t[:-1])} ({NUMBER_UNITS[t[-1]]})"
    return words(name)


def _plural(word: str) -> bool:
    if word in IRREGULAR_PLURALS:
        return True
    return word.endswith("s") and not word.endswith(("ss", "us", "is")) and word not in NOT_PLURAL and len(word) > 2


def _counts_things(phrase: str) -> bool:
    """True when a phrase names things to count: 'pages', 'vehicles affected', 'cars on hand', 'flight hours'.

    False for a plural that is an amount ('gross earnings') or one that only modifies a noun ('rights fee').
    """
    head = re.split(r" (?:of|per|in|since) ", phrase)[0].split(" ")
    first, last = head[0], head[-1]
    if first in MASS_PLURALS or last in MASS_PLURALS:
        return False
    if _plural(first) and (
        len(head) == 1 or head[1] in COUNT_PREPOSITIONS or last in COUNT_TAILS or _is_participle(last)
    ):
        return True
    return len(head) > 1 and _plural(last)


@cache
def _num(name: str) -> _Num:
    phrase = _number_phrase(name)
    if is_calendar_year({"name": name}):
        return _Num(phrase, None, "year")
    core, bracket, unit = phrase.partition(" (")
    unit = bracket + unit
    kind = "level" if set(name.split("_")) & LEVEL_TOKENS or unit == " (%)" else "size"
    if core.startswith("number of "):
        return _Num(phrase, None if unit else core[len("number of ") :], "count")  # num_people, number_of_tracks
    prefix, rest = "", core
    for p in COUNT_PREFIXES:
        if core.startswith(p):
            prefix, rest = p, core[len(p) :]
            break
    if not _counts_things(rest) or (unit and unit[2:-1] not in SCALE_UNITS):
        return _Num(phrase, None, kind)
    # "more than 3,000 total acres" reads well; "more than 20 maximum guests" does not.
    count = core if prefix in ("", "total ") else None
    scale = unit[2:-2] + " " if unit else ""  # " (millions)" -> "million "
    return _Num(f"{prefix}number of {rest}{unit}", count, "count", scale)


def num_words(name: str) -> str:
    """A number column as a noun phrase: vehicles_affected -> 'number of vehicles affected',
    quantity_bushels -> 'quantity (bushels)', founded_year -> 'year founded', fico_score -> 'FICO score'."""
    return _num(name).noun


def count_words(name: str) -> str | None:
    """The plural a count column counts, for 'more than 800 pages': pages -> 'pages'; None for a measure."""
    return _num(name).count


def column_words(col: dict) -> str:
    """Any column in plain words, by its role: a noun phrase for a number, a date, or a category."""
    name = col["name"]
    if col["role"] == "number":
        return num_words(name)
    if col["role"] == "date":
        return date_words(name)
    if col["role"] == "category":
        return cat_words(name)
    if col["role"] == "flag":
        return f"{flag_words(name)} flag"
    return words(name)


def _plural_noun(noun: str) -> str:
    """'FICO score' -> 'FICO scores', 'price per unit' -> 'prices per unit', 'year founded' -> 'years founded';
    a mass noun such as 'attendance' stays singular."""
    if noun.startswith("year "):
        return "years " + noun[5:]
    cuts = [noun.find(s) for s in (" (", " per ", " of ", " in ", " to ", " from ", " for ") if s in noun]
    cut = min(cuts, default=len(noun))
    ws, tail = noun[:cut].split(" "), noun[cut:]
    i = len(ws) - 1
    while i > 0 and _is_participle(ws[i]):
        i -= 1  # 'amount paid' -> 'amounts paid'
    if ws[i] not in PLURAL_HEADS:
        return noun
    ws[i] = plural_words(ws[i])
    return " ".join(ws) + tail


def _extreme_word(num: _Num, desc: bool, drawn: str) -> str:
    """The superlative for a column: 'latest' for a year, 'highest' for a score or a price, else the drawn word."""
    if num.kind == "year":
        return "latest" if desc else "earliest"
    if num.kind == "level":
        return "highest" if desc else "lowest"
    return drawn


def _most(col: dict, desc: bool, drawn: str, many: bool = False) -> str:
    """What 'the' precedes in 'have the ...': 'most pages', 'latest year founded', and 'highest FICO scores'
    when `many` rows are asked for."""
    num = _num(col["name"])
    if num.count:
        return f"{'most' if desc else 'fewest'} {num.count}"
    return f"{_extreme_word(num, desc, drawn)} {_plural_noun(num.noun) if many else num.noun}"


def _agg_phrase(agg: str, col: dict, rng: random.Random) -> str:
    """'total capacity', 'average number of pages', 'earliest year founded', or 'sum of the total hours'
    where the column name already says total."""
    first = col["name"].split("_")[0]
    # The word is drawn exactly when it always was, by the column's name, so a seed gives the same queries.
    if (agg == "SUM" and first == "total") or (agg == "AVG" and first in ("avg", "average")):
        drawn = AGG_WORDS[agg][0]
    else:
        drawn = rng.choice(AGG_WORDS[agg])
    num = _num(col["name"])
    nw, lead = num.noun, num.noun.split(" ")[0]
    if agg == "SUM" and lead == "total":
        return f"sum of the {nw}"
    if agg == "AVG" and lead in ("average", "mean"):
        return f"mean of the {nw}"
    if agg in ("MIN", "MAX"):
        drawn = _extreme_word(num, agg == "MAX", drawn)
    return f"{drawn} {nw}"


def _avg_of(nw: str) -> str:
    """'average age', or 'mean of the average dwell time' when the column name already says average."""
    return f"mean of the {nw}" if nw.split(" ")[0] in ("average", "mean") else f"average {nw}"


def _an_avg(nw: str) -> str:
    """'an average age', or just 'an average dwell time' when the column name already says average."""
    return f"an {nw}" if nw.split(" ")[0] in ("average", "mean") else f"an average {nw}"


def _side(col: dict, above: bool) -> str:
    """'above' or 'below', or 'later than' and 'earlier than' for a year."""
    if _num(col["name"]).kind == "year":
        return "later than" if above else "earlier than"
    return "above" if above else "below"


def _have_vs(col: dict, above: bool, side: str) -> str:
    """What 'have' takes before 'the average': 'more pages than', 'a year founded later than', 'a capacity above'."""
    num = _num(col["name"])
    if num.count:
        return f"{'more' if above else 'fewer'} {num.count} than"
    if num.kind == "year":
        return f"{_some(num.noun)} {'later' if above else 'earlier'} than"
    return f"{_some(num.noun)} {side}"


def _the_avg(col: dict) -> str:
    """What follows 'the' after _have_vs: just 'average' after 'more pages than', else 'average capacity'."""
    num = _num(col["name"])
    return "average" if num.count else _avg_of(num.noun)


def _say(value: str) -> str:
    """A category value as it appears in a question, quoted so the exact text is clear."""
    return f'"{value}"' if "'" in value else f"'{value}'"


def is_calendar_year(col: dict) -> bool:
    """founded_year or year_built, but not carloads_per_year, which is a rate."""
    tokens = col["name"].split("_")
    return "year" in tokens and "per" not in tokens


def fmt_number(value: int | float, col: dict) -> str:
    if is_calendar_year(col):
        return str(value)
    if isinstance(value, int) or float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def fmt_date(iso: str) -> str:
    d = datetime.date.fromisoformat(iso)
    return f"{calendar.month_name[d.month]} {d.day}, {d.year}"


# ---------------------------------------------------------------- SQL helpers


def q(ident: str) -> str:
    """Quote an identifier only if it needs it."""
    if PLAIN_IDENTIFIER.match(ident) and ident not in SQLITE_KEYWORDS:
        return ident
    return '"' + ident.replace('"', '""') + '"'


def sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def sql_num(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _round_sig(x: float, sig: int) -> float:
    return float(f"{x:.{sig}g}")


def year_threshold(col: dict, quantile: float) -> int:
    """A round, plausible year inside (min, max): a century, decade, or 5-year mark.

    A range that reaches back before 1000 (year_made from -3000) uses only its part from 1000 on.
    """
    lo, hi = int(col["min"]), int(col["max"])
    if lo < 1000 < hi - 100:
        lo = 1000
    span = hi - lo
    step = 100 if span >= 400 else 10 if span >= 30 else 5 if span >= 10 else 1
    marks = [y for y in range(lo - lo % step, hi, step) if lo < y < hi]
    if not marks:
        return round(lo + quantile * span)
    return marks[round(quantile * (len(marks) - 1))]


def _spread_point(col: dict, quantile: float) -> float:
    """The value at a quantile of how fill.py spreads the column: on a log scale when the range is wide."""
    lo, hi = col["min"], col["max"]
    if lo > 0 and hi / lo >= 100:
        return math.exp(math.log(lo) + quantile * (math.log(hi) - math.log(lo)))
    if lo <= 0 and hi >= 1000:
        return math.exp(quantile * math.log(hi))
    return lo + quantile * (hi - lo)


def mean_point(col: dict) -> float:
    """The expected mean of the column as fill.py draws it; a group's average sits near it."""
    lo, hi = col["min"], col["max"]
    if lo > 0 and hi / lo >= 100:
        return (hi - lo) / math.log(hi / lo)
    if lo <= 0 and hi >= 1000:
        return 0.9 * (hi - 1) / math.log(hi) + 0.1 * (lo + 1) / 2
    return (lo + hi) / 2


def threshold(col: dict, quantile: float) -> int | float:
    """A round number inside (min, max) near the given quantile of the column."""
    if is_calendar_year(col):
        return year_threshold(col, quantile)
    return nice_number(_spread_point(col, quantile), col)


def nice_number(x: float, col: dict) -> int | float:
    """The roundest number near x that stays strictly inside the column's (min, max)."""
    lo, hi = col["min"], col["max"]
    tolerance = min(0.1 * (hi - lo), 0.3 * abs(x)) if x else 0.1 * (hi - lo)
    is_int = col["type"] == "integer"
    for sig in range(1, 8):
        v = _round_sig(x, sig)
        if is_int:
            v = round(v)
        if lo < v < hi and abs(v - x) <= tolerance:
            return int(v) if is_int or float(v).is_integer() else v
    return round(x) if is_int else round(x, 4)


# The quantiles a numeric cutoff is drawn from: the middle of the column, or its bottom or top tenth.
MIDDLE_QUANTILES = (0.3, 0.5, 0.7)
LOW_QUANTILES = (0.05, 0.1, 0.15)
HIGH_QUANTILES = (0.85, 0.9, 0.95)


def number_cutoffs(col: dict) -> list[int | float]:
    """Every round cutoff a question can compare this number column with.

    fill.py plants each one in the copies, so "more than 500" and "at least 500" give different answers.
    """
    return sorted({threshold(col, p) for p in LOW_QUANTILES + MIDDLE_QUANTILES + HIGH_QUANTILES})


# ---------------------------------------------------------------- the design


@dataclass
class _Table:
    name: str
    pk: str
    columns: list[dict]
    sing: str  # "facility"
    plural: str  # "facilities"
    prefix: str  # what qualifies a column: "facility" in "facility type"

    def role(self, *roles: str) -> list[dict]:
        return [c for c in self.columns if c["role"] in roles]

    @property
    def name_cols(self) -> list[str]:
        """The column(s) that name a row: an entity name, or a first and last name."""
        entity = self.role("entity_name")
        if entity:
            return [entity[0]["name"]]
        first, last = self.role("first_name"), self.role("last_name")
        if first and last:
            return [first[0]["name"], last[0]["name"]]
        return []

    @property
    def name_word(self) -> str:
        cols = self.name_cols
        return "first and last name" if len(cols) == 2 else words(cols[0])

    @property
    def name_words(self) -> str:
        cols = self.name_cols
        return "first and last names" if len(cols) == 2 else plural_words(words(cols[0]))

    @property
    def poss(self) -> str:
        """'their' for a row that is a person (it has a first and last name), else 'its'."""
        return "their" if len(self.name_cols) == 2 else "its"

    def qual(self, col: dict) -> str:
        """A column named with its table: 'hotel city', or 'facility type' when the name already says it."""
        w = cat_words(col["name"]) if col["role"] == "category" else words(col["name"])
        prefix_last = self.prefix.split(" ")[-1]
        if w == self.prefix or w.startswith(self.prefix + " "):
            return w
        if w.split(" ")[0] == prefix_last:
            return f"{self.prefix} {w.split(' ', 1)[1]}" if " " in w else self.prefix
        return f"{self.prefix} {w}"


def _nouns(table_name: str) -> tuple[str, str, str]:
    tokens = table_name.split("_")
    head, last = tokens[:-1], tokens[-1]
    full = _plain(tokens)
    if last in MEMBER_NOUNS:
        return f"{full} member", f"{full} members", full
    if last in SAME_PLURAL:
        return full, full, full
    if last in IRREGULAR_SINGULAR or (last.endswith("s") and not last.endswith(("ss", "us", "is"))):
        sing = " ".join([_plain(head), singular_word(last)]).strip() if head else singular_word(last)
        return sing, full, sing
    return f"{full} record", f"{full} records", full


@dataclass(frozen=True)
class _Link:
    child: _Table
    fk: str
    parent: _Table

    @property
    def on(self) -> str:
        return f"{q(self.child.name)}.{q(self.fk)} = {q(self.parent.name)}.{q(self.parent.pk)}"


class _Design:
    def __init__(self, schema: dict):
        self.tables: list[_Table] = []
        for t in schema["tables"]:
            sing, plural, prefix = _nouns(t["name"])
            self.tables.append(_Table(t["name"], t["primary_key"], t["columns"], sing, plural, prefix))
        by_name = {t.name: t for t in self.tables}
        # Links a question can name without saying which one: a child with 2 links to one parent is skipped.
        self.links: list[_Link] = []
        for t in self.tables:
            fks = t.role("fk")
            targets = Counter(c["references"]["table"] for c in fks)
            for c in fks:
                parent = c["references"]["table"]
                if targets[parent] == 1:
                    self.links.append(_Link(t, c["name"], by_name[parent]))


# ---------------------------------------------------------------- candidates


@dataclass
class _Cand:
    shape: str
    template: str
    table: str
    sql: str
    question: str
    columns: list[tuple[str, str]]
    joins: int = 0
    grouped: bool = False
    nested: bool = False
    limit: int | None = None
    tie_sql: str | None = None
    single_row: bool = False
    unique_names: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()  # each WHERE predicate and HAVING clause, as written in sql

    @property
    def difficulty(self) -> str:
        if self.nested or self.joins >= 2 or (self.joins and self.grouped):
            return "hard"
        if self.shape in ("filter", "aggregate") and not self.joins:
            return "easy"
        return "medium"


@dataclass(frozen=True)
class _Cond:
    sql: str
    has: str  # follows "have": "a facility type of 'hospital'", "more than 800 pages"
    whose: str  # follows a plural noun: "whose facility type is 'hospital'", "with more than 800 pages"
    columns: tuple[tuple[str, str], ...]


def _ref(t: _Table, col: str, qualify: bool) -> str:
    return f"{q(t.name)}.{q(col)}" if qualify else q(col)


def _cat_cond(t: _Table, col: dict, rng: random.Random, qualify: bool) -> _Cond:
    value = rng.choice(col["values"])
    w = cat_words(col["name"])
    return _Cond(
        f"{_ref(t, col['name'], qualify)} = {sql_str(value)}",
        f"{_some(w)} of {_say(value)}",
        f"whose {w} {_is(w)} {_say(value)}",
        ((t.name, col["name"]),),
    )


def _num_cond(t: _Table, col: dict, rng: random.Random, qualify: bool, extreme: bool = False) -> _Cond:
    """A cutoff near the middle of the column, or in its top or bottom tenth when `extreme`."""
    above = rng.random() < 0.6
    if extreme:
        quantile = rng.choice(HIGH_QUANTILES) if above else rng.choice(LOW_QUANTILES)
    else:
        quantile = rng.choice(MIDDLE_QUANTILES)
    value = threshold(col, quantile)  # always one of number_cutoffs(col), which fill.py plants
    op, word = (">", rng.choice(ABOVE)) if above else ("<", rng.choice(BELOW))
    sql, used = f"{_ref(t, col['name'], qualify)} {op} {sql_num(value)}", ((t.name, col["name"]),)
    num, said = _num(col["name"]), fmt_number(value, col)
    # Sometimes "a high price (above 50)": the vague word of an ambiguous question, with the cutoff that pins it.
    level = num.kind != "year" and _wording_rng("level", sql).random() < LEVEL_SHARE
    if not level and not num.count and num.kind == "size" and num.noun.endswith(tuple(f"({u})" for u in TIME_UNITS)):
        level = _wording_rng("long", sql).random() < LONG_SHARE  # more "a long stay (over 5 days)"
    if num.count:  # "more than 800 pages", not "a number of pages above 800"
        how = COUNT_COMPARE[word]
        if how == "fewer than" and col["type"] != "integer":
            how = "less than"
        has = f"{how} {said} {num.scale}{num.count}"
        if level:  # "a high number of pages (more than 800)"
            scaled = f"{said} {num.scale.strip()}" if num.scale else said
            has = f"a {'high' if above else 'low'} number of {num.count} ({how} {scaled})"
        return _Cond(sql, has, f"with {has}", used)
    if num.kind == "year":
        word = "after" if above else "before"
    w = num.noun
    if level:  # "a high FICO score (above 700)", "a large floor area (above 5,000 square feet)"
        core, _, unit = w.partition(" (")
        unit = unit.removesuffix(")")
        if num.kind == "level":
            adj = "high" if above else "low"
        elif unit in TIME_UNITS:  # "a long transit time (over 16 days)"
            adj = "long" if above else "short"
        else:
            adj = "large" if above else "small"
        bound = f"{said}{unit}" if unit == "%" else f"{said} {unit}" if unit else said
        if unit.startswith("best"):  # "series length (best of)" has no unit to put after the number
            bound = said
        has = f"{_some(f'{adj} {core}')} ({word} {bound})"
        return _Cond(sql, has, f"with {has}", used)
    return _Cond(sql, f"{_some(w)} {word} {said}", f"whose {w} {_is(w)} {word} {said}", used)


def _flag_cond(t: _Table, col: dict, rng: random.Random, qualify: bool) -> _Cond:
    value = 1 if rng.random() < 0.7 else 0
    truth = "true" if value else "false"
    w = flag_words(col["name"])
    return _Cond(
        f"{_ref(t, col['name'], qualify)} = {value}",
        f"the {w} flag set to {truth}",
        f"whose {w} flag is {truth}",
        ((t.name, col["name"]),),
    )


_COND_BUILDERS = {"category": _cat_cond, "number": _num_cond, "flag": _flag_cond}


def _conds(t: _Table, rng: random.Random, qualify: bool = False, roles=("category", "number", "flag")) -> list[_Cond]:
    return [_COND_BUILDERS[c["role"]](t, c, rng, qualify) for c in t.columns if c["role"] in roles]


def _aggs(col: dict) -> list[str]:
    aggs = ["AVG", "MIN", "MAX"]
    if not set(col["name"].split("_")) & NO_SUM_TOKENS:
        aggs.append("SUM")
    return aggs


def _names_sql(t: _Table, qualify: bool = False) -> str:
    return ", ".join(_ref(t, c, qualify) for c in t.name_cols)


def _name_columns(t: _Table) -> list[tuple[str, str]]:
    return [(t.name, c) for c in t.name_cols]


def _pick(rng: random.Random, options: list[str]) -> str:
    return rng.choice(options)


# ---------------------------------------------------------------- wording variety
#
# Some words appeared only in questions to decline ("our", "top 5", "highest first", "list every ... with its",
# "a high ...", "were"), so a classifier on the text alone could tell them apart without reading the schema
# (experiments/wording_tells). The helpers below give a share of answerable questions the same words, with the
# same meaning: "our top 5 drivers by rating" is still ORDER BY rating DESC LIMIT 5, and "a high price (above 50)"
# still names its cutoff. Each draw comes from a generator seeded by the question itself, never from the
# template's own generator, so every query, literal, and cutoff stays exactly as it was drawn.

POSSESSIVE_SHARE = 0.25  # "How many of our shipments ...", "Which of our drivers ..."
ORDER_SHARE = 0.3  # "our top 5 ... by ...", "..., highest first", "in order of ..."
EVERY_SHARE = 0.25  # "List every region with its number of stores."
LEVEL_SHARE = 0.2  # "a high price (above 50)", "a low rating (below 2)"
PAST_SHARE = 0.3  # "How many orders were shipped in 2021?"
# Twins of the words vague and forecast questions need ("best", "strongest", "recent", "long", "will", "next"),
# each used with a meaning the question pins down: a named measure, a stated date, a stated cutoff.
BEST_SHARE = 0.3  # "Which are our 3 best drivers by average rating?" on ORDER BY rating DESC
RECENT_SHARE = 0.3  # "How many orders were shipped recently, on or after January 1, 2023?"
LONG_SHARE = 0.3  # "a long transit time (over 16 days)" on a duration column
SPAN_SHARE = 0.25  # "over the 3 years from January 1, 2021 through December 31, 2023"
FUTURE_SHARE = 0.35  # "How many invoices will fall due in 2027?" on a due, scheduled, or expiry date
FUTURE_FROM_YEAR = 2027  # "will" only for dates after the data was built (December 2026)

# Measures where a higher value is plainly better, so "best" or "strongest" means the highest. A name needs
# one of these words and none of the words after it ("plaque score" and "votes against" are not).
GOOD_MEASURE_TOKENS = {
    "rating",
    "stars",
    "score",
    "revenue",
    "sold",
    "sales",
    "earnings",
    "winnings",
    "attendance",
    "attendees",
    "viewers",
    "views",
    "view",
    "pageviews",
    "likes",
    "like",
    "plays",
    "streams",
    "stream",
    "reads",
    "read",
    "visits",
    "ridership",
    "boardings",
    "impressions",
    "reached",
    "served",
    "completed",
    "assists",
    "points",
    "survival",
    "uptime",
    "yield",
    "helpful",
    "followers",
    "follower",
    "clicks",
    "reshares",
    "engaged",
    "conversion",
    "margin",
    "return",
    "valuation",
    "raised",
    "aum",
    "assets",
    "deposits",
    "punctuality",
}
BAD_MEASURE_TOKENS = {
    "dependency",
    "plaque",
    "risk",
    "pain",
    "severity",
    "home",
    "away",
    "against",
    "lost",
    "fee",
    "cost",
    "share",
    "sharing",
    "reported",
    "class",
    "gcs",
    "glasgow",
    "cognitive",
    "target",
    "security",
    "planned",
    "max",
    "min",
}
# Measures where a lower value is plainly better: "the best line by lowest total delay" means the smallest.
LOWER_BETTER_TOKENS = {
    "cost",
    "costs",
    "delay",
    "late",
    "defect",
    "defects",
    "violations",
    "violation",
    "complaints",
    "deficiencies",
    "deficiency",
    "downtime",
    "injuries",
    "deaths",
    "lost",
    "loss",
    "losses",
    "damage",
    "wait",
    "response",
    "resolution",
    "offline",
}
# Date columns that record a planned or scheduled event, by the verb "will" takes: "will fall due in 2024".
PLANNED_DATES = {
    "due_date": "fall due",
    "due_on": "fall due",
    "scheduled_date": "take place",
    "scheduled_on": "take place",
    "planned_date": "take place",
    "booked_for_date": "take place",
    "estimated_delivery": "be delivered",
    "expected_delivery": "be delivered",
    "ships_by": "have to ship",
    "deadline": "reach their deadline",
}
# Category columns that record how a planned event turned out, which "will" cannot sit beside.
STATUS_TOKENS = {"status", "state", "outcome", "result", "disposition", "stage", "resolution"}
PLANNED_TOKENS = {
    "expires": "expire",
    "expiry": "expire",
    "expiration": "expire",
    "maturity": "mature",
    "matures": "mature",
    "renewal": "come up for renewal",
    "renews": "come up for renewal",
}


def _wording_rng(*key: str) -> random.Random:
    return random.Random("wording:" + "\x1f".join(key))


def _vary(question: str, variants: list[str], share: float, family: str) -> str:
    """The question, or with probability `share` one of the equivalent `variants`."""
    if not variants:
        return question
    r = _wording_rng(family, question)
    return r.choice(variants) if r.random() < share else question


def _our_options(question: str, plural: str) -> list[str]:
    """The question with its subject made possessive or first person, every way that reads naturally."""
    p = re.escape(plural)
    rules = [
        (rf"\bHow many {p} are there\b", f"How many {plural} do we have"),
        (rf"\bHow many {p} ", f"How many of our {plural} "),
        (rf"\bCount the {p} ", f"Count our {plural} "),
        (rf"\bWhich {p} ", f"Which of our {plural} "),
        (rf"\bWhich (\d+) {p} ", rf"Which \1 of our {plural} "),
        (rf"\bAmong {p} ", f"Among our {plural} "),
        (rf"\bacross all {p}\b", f"across all our {plural}"),
        (rf"\bof all {p}\b", f"of all our {plural}"),
        (rf"\bamong {p}\b", f"among our {plural}"),
        (rf"\bin {p}\b", f"in our {plural}"),
        (rf"(?<!number) of {p}(?= whose| with| that| for| by|[?.])", f" of our {plural}"),
    ]
    out = []
    for pattern, new in rules:
        changed, n = re.subn(pattern, new, question, count=1)
        if n and changed not in out:
            out.append(changed)
    return out


def _possessive(c: _Cand, tables: dict[str, _Table]) -> str:
    """Some questions ask about 'our' rows; the table is the same, so the query is too."""
    if " our " in f" {c.question} " or " we " in f" {c.question} ":
        return c.question
    return _vary(c.question, _our_options(c.question, tables[c.table].plural), POSSESSIVE_SHARE, "our")


def _first(col: dict, desc: bool) -> str:
    """Which end of an ordered list comes first: 'highest first', 'latest first'."""
    if _num(col["name"]).kind == "year":
        return "latest first" if desc else "earliest first"
    return "highest first" if desc else "lowest first"


def _past_verb(name: str) -> str | None:
    """The participle a date column records, for 'were shipped in 2021': shipped_on -> 'shipped',
    first_published -> 'first published', date_hired -> 'hired'; None when the name has none."""
    if name in DATE_PHRASES:
        return None
    tokens = name.split("_")
    if tokens[0] == "date":
        tokens = tokens[1:]
    elif tokens[-1] in ("on", "at", "date"):
        tokens = tokens[:-1]
    if not tokens or len(tokens) > 2 or not _is_participle(tokens[-1]):
        return None
    if len(tokens) == 2 and tokens[0] not in ("first", "last"):
        return None
    return " ".join(tokens)


def good_measure(name: str) -> bool:
    """True when a higher value of a number column is plainly better, so 'the best' means the highest."""
    if is_calendar_year({"name": name}):
        return False
    tokens = set(name.split("_"))
    good = tokens & GOOD_MEASURE_TOKENS or "on_time" in name  # on_time_rate: higher is better
    return bool(good) and not tokens & BAD_MEASURE_TOKENS


def lower_better(name: str) -> bool:
    """True when a lower value of a number column is plainly better: a cost, a delay, a count of defects."""
    tokens = set(name.split("_"))
    skip = {"max", "min", "target", "planned", "share", "budget"}
    return bool(tokens & LOWER_BETTER_TOKENS) and not tokens & skip and not good_measure(name)


def _sells(name: str) -> bool:
    """A count of sales, for 'best-selling': units_sold, copies_sold, tickets_sold."""
    return bool({"sold", "sales"} & set(name.split("_"))) and good_measure(name)


def planned_event(name: str) -> str | None:
    """The verb 'will' takes for a date column that records a planned event: due_date -> 'fall due',
    lease_expires -> 'expire'; None for a column that records something that already happened."""
    if name in PLANNED_DATES:
        return PLANNED_DATES[name]
    tokens = name.split("_")
    for token in tokens:
        if token in PLANNED_TOKENS:
            return PLANNED_TOKENS[token]
    if tokens[0] in ("contract", "lease", "term", "policy", "subscription") and tokens[1:2] in (["end"], ["ends"]):
        return "end"
    return None


def _best_twins(
    n: dict, desc: bool, many: int | None, P: str, sing: str, name: str, names: str, poss: str
) -> list[str]:
    """Questions that rank by a good measure with 'best', 'strongest', 'top-performing', 'most successful',
    or 'best-selling', always naming the measure: 'Which are our 3 best drivers by average rating?'. Ranked
    from the bottom, a measure where lower is better says so: 'the 3 best lines by lowest total delay'.

    `many` is the N of an ORDER BY ... LIMIT N, or None for the single row with the maximum or minimum."""
    nw = num_words(n["name"])
    if not desc:
        if not lower_better(n["name"]):
            return []
        if many is None:
            return [
                f"Which is our best {sing} by lowest {nw}? Give {poss} {name}.",
                f"What is the {name} of the best {sing} by lowest {nw}?",
            ]
        return [
            f"Which are our {many} best {P} by lowest {nw}? Give their {names}.",
            f"List the {names} of the {many} best {P} by lowest {nw}.",
        ]
    if not good_measure(n["name"]):
        return []
    if many is None:
        out = [
            f"Which is our best {sing} by {nw}? Give {poss} {name}.",
            f"What is the {name} of the strongest {sing} by {nw}?",
            f"Which {sing} is the top performer by {nw}? Give {poss} {name}.",
            f"What is the {name} of the most successful {sing} by {nw}?",
        ]
        if _sells(n["name"]):
            out.append(f"Which is the best-selling {sing} by {nw}? Give {poss} {name}.")
        return out
    out = [
        f"Which are our {many} best {P} by {nw}? Give their {names}.",
        f"List the {names} of the {many} strongest {P} by {nw}.",
        f"List the {names} of the {many} top-performing {P} by {nw}.",
        f"Which are the {many} most successful {P} by {nw}? Give their {names}.",
    ]
    if _sells(n["name"]):
        out.append(f"List the {names} of the {many} best-selling {P} by {nw}.")
    return out


# ---------------------------------------------------------------- templates, one function per shape


def _filter(d: _Design, rng: random.Random) -> list[_Cand]:
    out = []
    for t in d.tables:
        T, P = q(t.name), t.plural
        for c in _conds(t, rng):
            question = _pick(
                rng,
                [
                    f"How many {P} have {c.has}?",
                    f"Count the {P} {c.whose}.",
                    f"How many {P} are there {c.whose}?",
                ],
            )
            out.append(
                _Cand(
                    "filter",
                    "count",
                    t.name,
                    f"SELECT COUNT(*) FROM {T} WHERE {c.sql}",
                    question,
                    [*c.columns],
                    conditions=(c.sql,),
                )
            )
        if t.name_cols:
            for c in _conds(t, rng, roles=("category", "number")):
                question = _pick(
                    rng,
                    [
                        f"List the {t.name_words} of {P} {c.whose}.",
                        f"Which {P} have {c.has}? Give their {t.name_words}.",
                        f"What are the {t.name_words} of the {P} {c.whose}?",
                    ],
                )
                every = [
                    f"List every {t.sing} {c.whose}, with {t.poss} {t.name_word}.",
                    f"Give the {t.name_word} of every {t.sing} {c.whose}.",
                ]
                question = _vary(question, every, EVERY_SHARE, "every")
                sql = f"SELECT {_names_sql(t)} FROM {T} WHERE {c.sql}"
                cols = [*_name_columns(t), *c.columns]
                out.append(_Cand("filter", "list", t.name, sql, question, cols, conditions=(c.sql,)))
        cats, nums = t.role("category"), t.role("number")
        if cats and nums:
            c1 = _cat_cond(t, rng.choice(cats), rng, False)
            c2 = _num_cond(t, rng.choice(nums), rng, False)
            # "whose genre is 'x' and pages are ..." shares one "whose"; a count reads "with more than 800 pages".
            both = (
                f"{c1.whose} and {c2.whose.removeprefix('whose ')}"
                if c2.whose.startswith("whose ")
                else f"{c2.whose} {c1.whose}"
            )
            question = _pick(
                rng,
                [
                    f"How many {P} have {c1.has} and {c2.has}?",
                    f"Count the {P} {both}.",
                ],
            )
            sql = f"SELECT COUNT(*) FROM {T} WHERE {c1.sql} AND {c2.sql}"
            cols = [*c1.columns, *c2.columns]
            out.append(_Cand("filter", "count2", t.name, sql, question, cols, conditions=(c1.sql, c2.sql)))
    return out


def _aggregate(d: _Design, rng: random.Random) -> list[_Cand]:
    out = []
    for t in d.tables:
        T, P = q(t.name), t.plural
        for n in t.role("number"):
            agg = rng.choice(_aggs(n))
            aw = _agg_phrase(agg, n, rng)
            question = _pick(
                rng,
                [
                    f"What is the {aw} of all {P}?",
                    f"Across all {P}, what is the {aw}?",
                    f"Find the {aw} among {P}.",
                ],
            )
            sql = f"SELECT {agg}({q(n['name'])}) FROM {T}"
            out.append(_Cand("aggregate", "agg", t.name, sql, question, [(t.name, n["name"])]))

            filters = _conds(t, rng, roles=("category", "flag"))
            if filters:
                c = rng.choice(filters)
                agg = rng.choice(_aggs(n))
                aw = _agg_phrase(agg, n, rng)
                question = _pick(
                    rng,
                    [
                        f"What is the {aw} of {P} {c.whose}?",
                        f"Among {P} {c.whose}, what is the {aw}?",
                        f"Find the {aw} of the {P} that have {c.has}.",
                    ],
                )
                sql = f"SELECT {agg}({q(n['name'])}) FROM {T} WHERE {c.sql}"
                cols = [(t.name, n["name"]), *c.columns]
                out.append(_Cand("aggregate", "agg_where", t.name, sql, question, cols, conditions=(c.sql,)))
        nums = t.role("number")
        for cat in t.role("category"):
            if not nums:
                break
            c = _num_cond(t, rng.choice(nums), rng, False, extreme=True)  # a middle cutoff keeps every value
            cw = plural_words(cat_words(cat["name"]))
            question = _pick(
                rng,
                [
                    f"How many different {cw} appear among {P} {c.whose}?",
                    f"Among {P} {c.whose}, how many distinct {cw} are there?",
                ],
            )
            sql = f"SELECT COUNT(DISTINCT {q(cat['name'])}) FROM {T} WHERE {c.sql}"
            cols = [(t.name, cat["name"]), *c.columns]
            out.append(_Cand("aggregate", "distinct", t.name, sql, question, cols, conditions=(c.sql,)))
    return out


def _group_by(d: _Design, rng: random.Random) -> list[_Cand]:
    out = []
    for t in d.tables:
        T, P = q(t.name), t.plural
        nums = t.role("number")
        for cat in t.role("category"):
            C, cw = q(cat["name"]), cat_words(cat["name"])
            question = _pick(
                rng,
                [
                    f"How many {P} are there for each {cw}?",
                    f"For each {cw}, how many {P} are there?",
                    f"Count the {P} in each {cw}.",
                ],
            )
            question = _vary(question, [f"List every {cw} with its number of {P}."], EVERY_SHARE, "every")
            sql = f"SELECT {C}, COUNT(*) FROM {T} GROUP BY {C}"
            out.append(_Cand("group_by", "count", t.name, sql, question, [(t.name, cat["name"])], grouped=True))

            k = rng.choice((3, 5, 10, 20))
            question = _pick(
                rng,
                [
                    f"Which {plural_words(cw)} have more than {k} {P}?",
                    f"List the {plural_words(cw)} that have more than {k} {P}.",
                ],
            )
            sql = f"SELECT {C} FROM {T} GROUP BY {C} HAVING COUNT(*) > {k}"
            cols, having = [(t.name, cat["name"])], (f"COUNT(*) > {k}",)
            out.append(_Cand("group_by", "having_count", t.name, sql, question, cols, grouped=True, conditions=having))

            if not nums:
                continue
            n = rng.choice(nums)
            agg = rng.choice(_aggs(n))
            aw = _agg_phrase(agg, n, rng)
            question = _pick(
                rng,
                [
                    f"What is the {aw} of {P} for each {cw}?",
                    f"For each {cw}, what is the {aw} of {P}?",
                    f"Show the {aw} of {P} by {cw}.",
                ],
            )
            question = _vary(question, [f"List every {cw} with the {aw} of its {P}."], EVERY_SHARE, "every")
            sql = f"SELECT {C}, {agg}({q(n['name'])}) FROM {T} GROUP BY {C}"
            cols = [(t.name, cat["name"]), (t.name, n["name"])]
            out.append(_Cand("group_by", "agg", t.name, sql, question, cols, grouped=True))

            n = rng.choice(nums)
            # Near the column's expected mean, where group averages sit, so the cutoff splits the groups.
            if is_calendar_year(n):
                value = year_threshold(n, rng.choice((0.4, 0.5, 0.6)))
            else:
                value = nice_number(mean_point(n) * rng.choice((0.7, 0.85, 1.0, 1.15)), n)
            nw, said = num_words(n["name"]), fmt_number(value, n)
            above, greater = ("after", "later") if is_calendar_year(n) else ("above", "greater")
            question = _pick(
                rng,
                [
                    f"Among {P}, which {plural_words(cw)} have {_an_avg(nw)} {above} {said}?",
                    f"For which {plural_words(cw)} is the {_avg_of(nw)} of {P} {greater} than {said}?",
                ],
            )
            having = f"AVG({q(n['name'])}) > {sql_num(value)}"
            sql = f"SELECT {C} FROM {T} GROUP BY {C} HAVING {having}"
            cols = [(t.name, cat["name"]), (t.name, n["name"])]
            out.append(_Cand("group_by", "having_avg", t.name, sql, question, cols, grouped=True, conditions=(having,)))

            c = _num_cond(t, rng.choice(nums), rng, False)
            question = _pick(
                rng,
                [
                    # "Leave out ..." pins the reading the gold query takes: a group with no match is not listed.
                    f"For each {cw}, how many {P} have {c.has}? Leave out any {cw} with none.",
                    f"How many {P} {c.whose} are there in each {cw}? Skip any {cw} with none.",
                ],
            )
            every = [f"List every {cw} with its number of {P} {c.whose}, leaving out any {cw} with none."]
            question = _vary(question, every, EVERY_SHARE, "every")
            sql = f"SELECT {C}, COUNT(*) FROM {T} WHERE {c.sql} GROUP BY {C}"
            cols = [(t.name, cat["name"]), *c.columns]
            out.append(_Cand("group_by", "count_where", t.name, sql, question, cols, grouped=True, conditions=(c.sql,)))
    return out


def _join(d: _Design, rng: random.Random) -> list[_Cand]:
    out = []
    for link in d.links:
        c, p = link.child, link.parent
        C, Pt, cP, pP = q(c.name), q(p.name), c.plural, p.plural
        base = f"FROM {C} JOIN {Pt} ON {link.on}"
        for pc in _conds(p, rng, qualify=True):
            question = _pick(
                rng,
                [
                    f"How many {cP} are linked to {pP} {pc.whose}?",
                    f"Count the {cP} whose {p.sing} has {pc.has}.",
                    f"How many {cP} belong to {_a(p.sing)} {pc.whose}?",
                ],
            )
            out.append(
                _Cand(
                    "join",
                    "count",
                    c.name,
                    f"SELECT COUNT(*) {base} WHERE {pc.sql}",
                    question,
                    [*pc.columns],
                    1,
                    conditions=(pc.sql,),
                )
            )

        pconds = _conds(p, rng, qualify=True, roles=("category", "number"))
        for n in c.role("number"):
            if not pconds:
                break
            pc = rng.choice(pconds)
            agg = rng.choice(_aggs(n))
            aw = _agg_phrase(agg, n, rng)
            question = _pick(
                rng,
                [
                    f"What is the {aw} of {cP} whose {p.sing} has {pc.has}?",
                    f"Among {cP} linked to {pP} {pc.whose}, what is the {aw}?",
                ],
            )
            sql = f"SELECT {agg}({C}.{q(n['name'])}) {base} WHERE {pc.sql}"
            cols = [(c.name, n["name"]), *pc.columns]
            out.append(_Cand("join", "agg", c.name, sql, question, cols, 1, conditions=(pc.sql,)))

        if c.name_cols and pconds:
            pc = rng.choice(pconds)
            question = _pick(
                rng,
                [
                    f"List the {c.name_words} of {cP} whose {p.sing} has {pc.has}.",
                    f"What are the {c.name_words} of the {cP} linked to {pP} {pc.whose}?",
                ],
            )
            sql = f"SELECT {_names_sql(c, True)} {base} WHERE {pc.sql}"
            cols = [*_name_columns(c), *pc.columns]
            out.append(_Cand("join", "list", c.name, sql, question, cols, 1, conditions=(pc.sql,)))

        cconds = _conds(c, rng, qualify=True, roles=("category", "number"))
        if cconds and pconds:
            cc, pc = rng.choice(cconds), rng.choice(pconds)
            question = _pick(
                rng,
                [
                    f"How many {cP} have {cc.has} and belong to {_a(p.sing)} {pc.whose}?",
                    f"Count the {cP} {cc.whose} and whose {p.sing} has {pc.has}.",
                ],
            )
            sql = f"SELECT COUNT(*) {base} WHERE {cc.sql} AND {pc.sql}"
            cols = [*cc.columns, *pc.columns]
            out.append(_Cand("join", "count2", c.name, sql, question, cols, 1, conditions=(cc.sql, pc.sql)))

        for cat in p.role("category"):
            ref, pq = f"{Pt}.{q(cat['name'])}", p.qual(cat)
            question = _pick(
                rng,
                [
                    f"For each {pq}, how many {cP} are there? Leave out any {pq} with none.",
                    f"How many {cP} are there for each {pq}? Skip any {pq} with none.",
                    f"Count the {cP} by {pq}, skipping any {pq} with none.",
                ],
            )
            every = [f"List every {pq} with its number of {cP}, leaving out any {pq} with none."]
            question = _vary(question, every, EVERY_SHARE, "every")
            sql = f"SELECT {ref}, COUNT(*) {base} GROUP BY {ref}"
            out.append(_Cand("join", "group_count", c.name, sql, question, [(p.name, cat["name"])], 1, grouped=True))

            nums = c.role("number")
            if nums:
                n = rng.choice(nums)
                agg = rng.choice(_aggs(n))
                aw = _agg_phrase(agg, n, rng)
                question = _pick(
                    rng,
                    [
                        f"For each {pq} that has any {cP}, what is the {aw} of its {cP}?",
                        f"What is the {aw} of {cP} for each {pq}? Leave out any {pq} with no {cP}.",
                    ],
                )
                every = [f"For every {pq} that has any {cP}, give the {aw} of its {cP}."]
                question = _vary(question, every, EVERY_SHARE, "every")
                sql = f"SELECT {ref}, {agg}({C}.{q(n['name'])}) {base} GROUP BY {ref}"
                cols = [(p.name, cat["name"]), (c.name, n["name"])]
                out.append(_Cand("join", "group_agg", c.name, sql, question, cols, 1, grouped=True))

    # Two joins: grandchild -> child -> parent.
    for lower in d.links:
        for upper in d.links:
            if upper.child is not lower.parent:
                continue
            g, c, p = lower.child, lower.parent, upper.parent
            base = f"FROM {q(g.name)} JOIN {q(c.name)} ON {lower.on} JOIN {q(p.name)} ON {upper.on}"
            pconds = _conds(p, rng, qualify=True, roles=("category", "number"))
            if not pconds:
                continue
            pc = rng.choice(pconds)
            question = _pick(
                rng,
                [
                    f"How many {g.plural} are linked to {c.plural} whose {p.sing} has {pc.has}?",
                    f"Count the {g.plural} whose {c.sing} belongs to {_a(p.sing)} {pc.whose}.",
                ],
            )
            out.append(
                _Cand(
                    "join",
                    "chain_count",
                    g.name,
                    f"SELECT COUNT(*) {base} WHERE {pc.sql}",
                    question,
                    [*pc.columns],
                    2,
                    conditions=(pc.sql,),
                )
            )
            nums = g.role("number")
            if nums:
                n, pc = rng.choice(nums), rng.choice(pconds)
                agg = rng.choice(_aggs(n))
                aw = _agg_phrase(agg, n, rng)
                question = _pick(
                    rng,
                    [
                        f"What is the {aw} of {g.plural} linked to {c.plural} whose {p.sing} has {pc.has}?",
                        f"Among {g.plural} whose {c.sing} belongs to {_a(p.sing)} {pc.whose}, what is the {aw}?",
                    ],
                )
                sql = f"SELECT {agg}({q(g.name)}.{q(n['name'])}) {base} WHERE {pc.sql}"
                cols = [(g.name, n["name"]), *pc.columns]
                out.append(_Cand("join", "chain_agg", g.name, sql, question, cols, 2, conditions=(pc.sql,)))
    return out


def _top_words(desc: bool, rng: random.Random) -> str:
    return rng.choice(("highest", "largest")) if desc else rng.choice(("lowest", "smallest"))


def _order_limit(d: _Design, rng: random.Random) -> list[_Cand]:
    out = []
    for t in d.tables:
        T, P = q(t.name), t.plural
        for n in t.role("number"):
            N, desc = rng.choice((3, 5)), rng.random() < 0.7
            order = f"ORDER BY {q(n['name'])} {'DESC' if desc else 'ASC'}"
            tie = f"SELECT {q(n['name'])} FROM {T} {order} LIMIT {N + 1}"
            top = _top_words(desc, rng)
            best = _most(n, desc, top, many=True)  # "most pages", "highest FICO scores", "latest years founded"
            nw, first = num_words(n["name"]), _first(n, desc)
            if t.name_cols:
                question = _pick(
                    rng,
                    [
                        f"Which {N} {P} have the {best}? Give their {t.name_words}.",
                        f"List the {t.name_words} of the {N} {P} with the {best}.",
                    ],
                )
                ordered = [
                    f"List the {t.name_words} of the {N} {P} with the {best}, {first}.",
                    f"List the {N} {P} with the {best} in order of {nw}, {first}. Give their {t.name_words}.",
                ]
                if desc and _num(n["name"]).kind != "year":  # "top" says highest; for a year it could mean either
                    ordered += [
                        f"Which are our top {N} {P} by {nw}? Give their {t.name_words}.",
                        f"What are the {t.name_words} of the top {N} {P} by {nw}?",
                    ]
                question = _vary(question, ordered, ORDER_SHARE, "order")
                twins = _best_twins(n, desc, N, P, t.sing, t.name_word, t.name_words, t.poss)
                question = _vary(question, twins, BEST_SHARE, "best")
                sql = f"SELECT {_names_sql(t)} FROM {T} {order} LIMIT {N}"
                cols = [*_name_columns(t), (t.name, n["name"])]
                out.append(_Cand("order_limit", "top", t.name, sql, question, cols, limit=N, tie_sql=tie))

                cats = t.role("category")
                if cats:
                    c = _cat_cond(t, rng.choice(cats), rng, False)
                    N = rng.choice((2, 3))
                    question = _pick(
                        rng,
                        [
                            f"Among {P} {c.whose}, which {N} have the {best}? Give their {t.name_words}.",
                            f"List the {t.name_words} of the {N} {P} with the {best} among those {c.whose}.",
                        ],
                    )
                    ordered = [
                        f"Among {P} {c.whose}, list the {t.name_words} of the {N} with the {best}, {first}.",
                        f"Among {P} {c.whose}, list the {N} with the {best} in order of {nw}, {first}. "
                        f"Give their {t.name_words}.",
                    ]
                    if desc and _num(n["name"]).kind != "year":
                        ordered.append(
                            f"Among {P} {c.whose}, which are the top {N} by {nw}? Give their {t.name_words}."
                        )
                    question = _vary(question, ordered, ORDER_SHARE, "order")
                    if desc and good_measure(n["name"]):
                        twins = [
                            f"Among {P} {c.whose}, which {N} are the best by {nw}? Give their {t.name_words}.",
                            f"Among {P} {c.whose}, list the {t.name_words} of the {N} strongest by {nw}.",
                            f"Among {P} {c.whose}, which {N} are the most successful by {nw}? "
                            f"Give their {t.name_words}.",
                        ]
                        question = _vary(question, twins, BEST_SHARE, "best")
                    sql = f"SELECT {_names_sql(t)} FROM {T} WHERE {c.sql} {order} LIMIT {N}"
                    tie_w = f"SELECT {q(n['name'])} FROM {T} WHERE {c.sql} {order} LIMIT {N + 1}"
                    cols = [*_name_columns(t), (t.name, n["name"]), *c.columns]
                    out.append(
                        _Cand(
                            "order_limit",
                            "top_where",
                            t.name,
                            sql,
                            question,
                            cols,
                            limit=N,
                            tie_sql=tie_w,
                            conditions=(c.sql,),
                        )
                    )
            else:
                nw = num_words(n["name"])
                the = nw if _reads_plural(nw) else f"the {nw}"
                top = _extreme_word(_num(n["name"]), desc, top)
                question = _pick(
                    rng,
                    [
                        f"What are the {N} {top} values of {the} among {P}?",
                        f"List the {N} {top} values of {the} in {P}.",
                    ],
                )
                question = _vary(
                    question,
                    [
                        f"List the {N} {top} values of {the} in {P}, {top} first.",
                        f"List, in order, the {N} {top} values of {the} in {P}.",
                    ],
                    ORDER_SHARE,
                    "order",
                )
                sql = f"SELECT {q(n['name'])} FROM {T} {order} LIMIT {N}"
                out.append(
                    _Cand(
                        "order_limit", "top_values", t.name, sql, question, [(t.name, n["name"])], limit=N, tie_sql=tie
                    )
                )

        for cat in t.role("category"):
            N, cw = rng.choice((1, 2, 3)), cat_words(cat["name"])
            C = q(cat["name"])
            if N == 1:
                question = _pick(rng, [f"Which {cw} has the most {P}?", f"What is the most common {cw} among {P}?"])
            else:
                question = _pick(
                    rng,
                    [
                        f"Which {N} {plural_words(cw)} have the most {P}?",
                        f"List the {N} most common {plural_words(cw)} among {P}.",
                    ],
                )
                ordered = [
                    f"List the {N} most common {plural_words(cw)} among {P}, most common first.",
                    f"Which are the top {N} {plural_words(cw)} by number of {P}?",
                    f"Which are our top {N} {plural_words(cw)} by number of {P}, highest first?",
                ]
                question = _vary(question, ordered, ORDER_SHARE, "order")
            tail = f"FROM {T} GROUP BY {C} ORDER BY COUNT(*) DESC LIMIT"
            out.append(
                _Cand(
                    "order_limit",
                    "top_category",
                    t.name,
                    f"SELECT {C} {tail} {N}",
                    question,
                    [(t.name, cat["name"])],
                    grouped=True,
                    limit=N,
                    tie_sql=f"SELECT COUNT(*) {tail} {N + 1}",
                )
            )

    for link in d.links:
        c, p = link.child, link.parent
        if not p.name_cols:
            continue
        Pt = q(p.name)
        base = f"FROM {Pt} JOIN {q(c.name)} ON {link.on} GROUP BY {Pt}.{q(p.pk)}"
        N = rng.choice((1, 3, 5))
        if N == 1:
            question = _pick(
                rng,
                [
                    f"Which {p.sing} has the most {c.plural}? Give {p.poss} {p.name_word}.",
                    f"What is the {p.name_word} of the {p.sing} with the most {c.plural}?",
                ],
            )
        else:
            question = _pick(
                rng,
                [
                    f"Which {N} {p.plural} have the most {c.plural}? Give their {p.name_words}.",
                    f"List the {p.name_words} of the {N} {p.plural} with the most {c.plural}.",
                ],
            )
            ordered = [
                f"Which are our top {N} {p.plural} by number of {c.plural}? Give their {p.name_words}.",
                f"List the {p.name_words} of the {N} {p.plural} with the most {c.plural}, in order of their "
                f"number of {c.plural}, highest first.",
            ]
            question = _vary(question, ordered, ORDER_SHARE, "order")
        out.append(
            _Cand(
                "order_limit",
                "join_top_count",
                p.name,
                f"SELECT {_names_sql(p, True)} {base} ORDER BY COUNT(*) DESC LIMIT {N}",
                question,
                _name_columns(p),
                joins=1,
                grouped=True,
                limit=N,
                tie_sql=f"SELECT COUNT(*) {base} ORDER BY COUNT(*) DESC LIMIT {N + 1}",
                unique_names=(p.name,),
            )
        )
        sums = [n for n in c.role("number") if "SUM" in _aggs(n)]
        if sums:
            n, N = rng.choice(sums), rng.choice((3, 5))
            expr = f"SUM({q(c.name)}.{q(n['name'])})"
            total, cP = _agg_phrase("SUM", n, rng), c.plural
            question = _pick(
                rng,
                [
                    f"Which {N} {p.plural} have the highest {total} across their {cP}? Give their {p.name_words}.",
                    f"List the {p.name_words} of the {N} {p.plural} whose {cP} add up to the highest {total}.",
                ],
            )
            ordered = [
                f"Which are our top {N} {p.plural} by {total} across their {cP}? Give their {p.name_words}.",
                f"List the {p.name_words} of the {N} {p.plural} whose {cP} add up to the highest {total}, "
                "highest first.",
            ]
            question = _vary(question, ordered, ORDER_SHARE, "order")
            if good_measure(n["name"]):
                twins = [
                    f"Which are our {N} best {p.plural} by {total} across their {cP}? Give their {p.name_words}.",
                    f"List the {p.name_words} of the {N} strongest {p.plural} by {total} across their {cP}.",
                ]
                question = _vary(question, twins, BEST_SHARE, "best")
            out.append(
                _Cand(
                    "order_limit",
                    "join_top_sum",
                    p.name,
                    f"SELECT {_names_sql(p, True)} {base} ORDER BY {expr} DESC LIMIT {N}",
                    question,
                    [*_name_columns(p), (c.name, n["name"])],
                    joins=1,
                    grouped=True,
                    limit=N,
                    tie_sql=f"SELECT {expr} {base} ORDER BY {expr} DESC LIMIT {N + 1}",
                    unique_names=(p.name,),
                )
            )
    return out


def _subquery(d: _Design, rng: random.Random) -> list[_Cand]:
    out = []
    for t in d.tables:
        T, P = q(t.name), t.plural
        for n in t.role("number"):
            Nc, nw = q(n["name"]), num_words(n["name"])
            above = rng.random() < 0.7
            op, side = (">" if above else "<"), _side(n, above)
            vs = _have_vs(n, above, side)  # "a capacity above", "more pages than", "a year founded later than"
            avg = f"(SELECT AVG({Nc}) FROM {T})"
            vs_avg = (f"{Nc} {op} {avg}",)
            question = _pick(
                rng,
                [
                    f"How many {P} have {vs} the {_the_avg(n)} of all {P}?",
                    f"Count the {P} whose {nw} {_is(nw)} {side} the average across all {P}.",
                ],
            )
            sql = f"SELECT COUNT(*) FROM {T} WHERE {Nc} {op} {avg}"
            cols = [(t.name, n["name"])]
            out.append(_Cand("subquery", "avg_count", t.name, sql, question, cols, nested=True, conditions=vs_avg))
            if not t.name_cols:
                continue
            question = _pick(
                rng,
                [
                    f"Which {P} have {vs} the average for all {P}? Give their {t.name_words}.",
                    f"List the {t.name_words} of {P} whose {nw} {_is(nw)} {side} the {_avg_of(nw)} of all {P}.",
                ],
            )
            every = [f"List every {t.sing} with {vs} the average for all {P}, with {t.poss} {t.name_word}."]
            question = _vary(question, every, EVERY_SHARE, "every")
            sql = f"SELECT {_names_sql(t)} FROM {T} WHERE {Nc} {op} {avg}"
            cols = [*_name_columns(t), (t.name, n["name"])]
            out.append(_Cand("subquery", "avg_list", t.name, sql, question, cols, nested=True, conditions=vs_avg))

            agg = "MAX" if rng.random() < 0.6 else "MIN"
            best = _most(n, agg == "MAX", _top_words(agg == "MAX", rng))
            question = _pick(
                rng,
                [
                    f"Which {t.sing} has the {best}? Give {t.poss} {t.name_word}.",
                    f"What is the {t.name_word} of the {t.sing} with the {best}?",
                ],
            )
            twins = _best_twins(n, agg == "MAX", None, P, t.sing, t.name_word, t.name_words, t.poss)
            question = _vary(question, twins, BEST_SHARE, "best")
            top_cond = f"{Nc} = (SELECT {agg}({Nc}) FROM {T})"
            sql = f"SELECT {_names_sql(t)} FROM {T} WHERE {top_cond}"
            out.append(
                _Cand(
                    "subquery",
                    "extreme",
                    t.name,
                    sql,
                    question,
                    cols,
                    nested=True,
                    single_row=True,
                    conditions=(top_cond,),
                )
            )

        cats, nums = t.role("category"), t.role("number")
        if cats and nums:
            c, n = _cat_cond(t, rng.choice(cats), rng, False), rng.choice(nums)
            Nc, above, higher = q(n["name"]), _have_vs(n, True, "above"), _have_vs(n, True, "higher than")
            question = _pick(
                rng,
                [
                    f"How many {P} {c.whose} have {above} the {_the_avg(n)} of all {P}?",
                    f"Among {P} {c.whose}, how many have {higher} the average across all {P}?",
                ],
            )
            above_avg = f"{Nc} > (SELECT AVG({Nc}) FROM {T})"
            sql = f"SELECT COUNT(*) FROM {T} WHERE {c.sql} AND {above_avg}"
            cols, conds = [*c.columns, (t.name, n["name"])], (c.sql, above_avg)
            out.append(_Cand("subquery", "where_avg", t.name, sql, question, cols, nested=True, conditions=conds))

    for link in d.links:
        c, p = link.child, link.parent
        Pt, C, Fk = q(p.name), q(c.name), q(link.fk)
        cconds = _conds(c, rng, roles=("category", "number"))
        if cconds:
            cc = rng.choice(cconds)
            inner = f"(SELECT {Fk} FROM {C} WHERE {cc.sql})"
            question = _pick(
                rng,
                [
                    f"How many {p.plural} have at least one {c.sing} {cc.whose}?",
                    f"Count the {p.plural} that have {_a(c.sing)} {cc.whose}.",
                ],
            )
            sql = f"SELECT COUNT(*) FROM {Pt} WHERE {q(p.pk)} IN {inner}"
            conds = (f"{q(p.pk)} IN {inner}", cc.sql)
            out.append(
                _Cand("subquery", "in_count", p.name, sql, question, [*cc.columns], nested=True, conditions=conds)
            )
            if p.name_cols:
                cc = rng.choice(cconds)
                inner = f"(SELECT {Fk} FROM {C} WHERE {cc.sql})"
                question = _pick(
                    rng,
                    [
                        f"Which {p.plural} have at least one {c.sing} {cc.whose}? Give their {p.name_words}.",
                        f"List the {p.name_words} of {p.plural} that have {_a(c.sing)} {cc.whose}.",
                    ],
                )
                sql = f"SELECT {_names_sql(p)} FROM {Pt} WHERE {q(p.pk)} IN {inner}"
                cols = [*_name_columns(p), *cc.columns]
                out.append(
                    _Cand(
                        "subquery",
                        "in_list",
                        p.name,
                        sql,
                        question,
                        cols,
                        nested=True,
                        unique_names=(p.name,),
                        conditions=(f"{q(p.pk)} IN {inner}", cc.sql),
                    )
                )
        if p.name_cols:
            question = _pick(
                rng,
                [
                    f"Which {p.plural} have no {c.plural}? Give their {p.name_words}.",
                    f"List the {p.name_words} of {p.plural} without any {c.plural}.",
                ],
            )
            every = [f"List every {p.sing} with no {c.plural}, with {p.poss} {p.name_word}."]
            question = _vary(question, every, EVERY_SHARE, "every")
            none = f"{q(p.pk)} NOT IN (SELECT {Fk} FROM {C})"
            sql = f"SELECT {_names_sql(p)} FROM {Pt} WHERE {none}"
            out.append(
                _Cand("subquery", "not_in", p.name, sql, question, _name_columns(p), nested=True, conditions=(none,))
            )
    return out


def _full_years(col: dict) -> list[int]:
    lo, hi = datetime.date.fromisoformat(col["min"]), datetime.date.fromisoformat(col["max"])
    first = lo.year if (lo.month, lo.day) == (1, 1) else lo.year + 1
    last = hi.year if (hi.month, hi.day) == (12, 31) else hi.year - 1
    return list(range(first, last + 1))


def _year_window(col: dict, rng: random.Random) -> tuple[str, str] | None:
    """A window of at least 2 whole years inside the column's range, about a fifth to two fifths of it.

    It runs from January 1 through December 31, the 2 dates fill.py puts extra rows on, so a query that
    drops either end ("before December 31" for "through December 31") gets a different answer on some copy.
    A "...month" column holds only first days of months, so its window ends on December 1.
    """
    years = _full_years(col)
    if len(years) < 3:
        return None
    length = max(2, round(len(years) * rng.uniform(0.2, 0.4)))
    first = rng.randint(years[0], years[-1] - length + 1)
    last = first + length - 1
    return f"{first}-01-01", f"{last}-12-01" if "month" in col["name"] else f"{last}-12-31"


def _date_range(d: _Design, rng: random.Random) -> list[_Cand]:
    out = []
    for t in d.tables:
        T, P = q(t.name), t.plural
        for dc in t.role("date"):
            D, dw = q(dc["name"]), date_words(dc["name"])
            col = [(t.name, dc["name"])]
            pp = _past_verb(dc["name"])  # "shipped", for "How many orders were shipped in 2021?"

            def past(question: str, variants: list[str], pp=pp) -> str:
                return _vary(question, variants, PAST_SHARE, "past") if pp else question

            ev = planned_event(dc["name"])  # "fall due", for "How many invoices will fall due in 2024?"
            born = bool({"birth", "born"} & set(dc["name"].split("_")))  # "a recent birth date" reads wrong

            def future(question: str, variants: list[str], ev=ev) -> str:
                # "Will" only for dates still ahead: "How many surgeries will take place in 2016?" reads wrong.
                years_said = [int(y) for v in variants for y in re.findall(r"\b(?:19|20)\d\d\b", v)]
                if not ev or not years_said or min(years_said) < FUTURE_FROM_YEAR:
                    return question
                return _vary(question, variants, FUTURE_SHARE, "future")

            years = _full_years(dc)
            if years and len(years) <= 15:
                y = rng.choice(years)
                where = f"strftime('%Y', {D}) = '{y}'"
                question = _pick(
                    rng,
                    [f"How many {P} have {_some(dw)} in {y}?", f"Count the {P} whose {dw} falls in {y}."],
                )
                question = past(question, [f"How many {P} were {pp} in {y}?"])
                question = future(
                    question,
                    [f"How many {P} will {ev} in {y}?", f"How many {P} will there be with {_some(dw)} in {y}?"],
                )
                out.append(
                    _Cand(
                        "date_range",
                        "year_count",
                        t.name,
                        f"SELECT COUNT(*) FROM {T} WHERE {where}",
                        question,
                        col,
                        conditions=(where,),
                    )
                )
                nums = t.role("number")
                if nums:
                    n, y = rng.choice(nums), rng.choice(years)
                    where = f"strftime('%Y', {D}) = '{y}'"
                    agg = rng.choice(_aggs(n))
                    aw = _agg_phrase(agg, n, rng)
                    question = _pick(
                        rng,
                        [
                            f"What is the {aw} of {P} with {_some(dw)} in {y}?",
                            f"For {P} whose {dw} falls in {y}, what is the {aw}?",
                        ],
                    )
                    question = past(question, [f"What is the {aw} of {P} that were {pp} in {y}?"])
                    question = future(question, [f"What is the {aw} of {P} that will {ev} in {y}?"])
                    sql = f"SELECT {agg}({q(n['name'])}) FROM {T} WHERE {where}"
                    cols = [(t.name, n["name"]), *col]
                    out.append(_Cand("date_range", "year_agg", t.name, sql, question, cols, conditions=(where,)))

            window = _year_window(dc, rng)
            if window:
                a, b = window
                where = f"{D} BETWEEN '{a}' AND '{b}'"
                question = _pick(
                    rng,
                    [
                        f"How many {P} have {_some(dw)} between {fmt_date(a)} and {fmt_date(b)}, inclusive?",
                        f"Count the {P} whose {dw} {_is(dw)} from {fmt_date(a)} through {fmt_date(b)}.",
                    ],
                )
                question = past(
                    question, [f"How many {P} were {pp} between {fmt_date(a)} and {fmt_date(b)}, inclusive?"]
                )
                span = int(b[:4]) - int(a[:4]) + 1  # whole years: January 1 of the first through the last
                span_said = f"over the {span} years from {fmt_date(a)} through {fmt_date(b)}"
                # The span leads, so "over" cannot be read as "more than": "Over the 3 years from ..., how many ...".
                in_span = f"how many {P} have {_some(dw)} in that period?"
                question = _vary(question, [f"{span_said[0].upper()}{span_said[1:]}, {in_span}"], SPAN_SHARE, "span")
                # the window ends with the last full year, and that year has passed
                if int(b[:4]) == years[-1] < FUTURE_FROM_YEAR and not ev and not born:
                    recent_said = f"Over the most recent {span} full years, {fmt_date(a)} through {fmt_date(b)}"
                    question = _vary(question, [f"{recent_said}, {in_span}"], RECENT_SHARE, "recent")
                question = future(
                    question,
                    [
                        f"How many {P} will {ev} between {fmt_date(a)} and {fmt_date(b)}, inclusive?",
                        f"How many {P} will {ev} {span_said}?",
                        f"How many {P} will {ev} over the next {span} years, from {fmt_date(a)} through {fmt_date(b)}?",
                    ],
                )
                out.append(
                    _Cand(
                        "date_range",
                        "between_count",
                        t.name,
                        f"SELECT COUNT(*) FROM {T} WHERE {where}",
                        question,
                        col,
                        conditions=(where,),
                    )
                )
                if t.name_cols:
                    a, b = _year_window(dc, rng)
                    where = f"{D} BETWEEN '{a}' AND '{b}'"
                    start, end, is_ = fmt_date(a), fmt_date(b), _is(dw)
                    question = _pick(
                        rng,
                        [
                            f"List the {t.name_words} of {P} whose {dw} {is_} between {start} and {end}, inclusive.",
                            f"Which {P} have {_some(dw)} from {start} through {end}? Give their {t.name_words}.",
                        ],
                    )
                    question = past(
                        question, [f"Which {P} were {pp} from {start} through {end}? Give their {t.name_words}."]
                    )
                    every = [
                        f"List every {t.sing} whose {dw} {is_} from {start} through {end}, with {t.poss} {t.name_word}."
                    ]
                    question = _vary(question, every, EVERY_SHARE, "every")
                    span = int(b[:4]) - int(a[:4]) + 1
                    names = t.name_words
                    in_span = f"which {P} have {_some(dw)} in that period? Give their {names}."
                    span_q = f"Over the {span} years from {start} through {end}, {in_span}"
                    question = _vary(question, [span_q], SPAN_SHARE, "span")
                    if int(b[:4]) == years[-1] < FUTURE_FROM_YEAR and not ev and not born:
                        recent_q = f"Over the most recent {span} full years, {start} through {end}, {in_span}"
                        question = _vary(question, [recent_q], RECENT_SHARE, "recent")
                    question = future(
                        question,
                        [
                            f"Which {P} will {ev} from {start} through {end}? Give their {names}.",
                            f"Which {P} will {ev} over the next {span} years, from {start} through {end}? "
                            f"Give their {names}.",
                        ],
                    )
                    sql = f"SELECT {_names_sql(t)} FROM {T} WHERE {where}"
                    cols = [*_name_columns(t), *col]
                    out.append(_Cand("date_range", "between_list", t.name, sql, question, cols, conditions=(where,)))

            if len(years) >= 2:
                y = rng.choice(years[1:])
                cut = f"{y}-01-01"
                if rng.random() < 0.5:
                    where, said = f"{D} >= '{cut}'", f"on or after {fmt_date(cut)}"
                else:
                    where, said = f"{D} < '{cut}'", f"before {fmt_date(cut)}"
                # "recent" only for a later-than cutoff in the later half of the column's years, never for a plan.
                recent = ">=" in where and years[len(years) // 2] <= y < FUTURE_FROM_YEAR and not ev and not born

                def lately(question: str, variants: list[str], recent=recent) -> str:
                    return _vary(question, variants, RECENT_SHARE, "recent") if recent else question

                cats = t.role("category")
                if cats:
                    c = _cat_cond(t, rng.choice(cats), rng, False)
                    question = _pick(
                        rng,
                        [
                            f"How many {P} {c.whose} have {_some(dw)} {said}?",
                            f"Count the {P} {c.whose} and whose {dw} {_is(dw)} {said}.",
                        ],
                    )
                    question = past(question, [f"How many {P} {c.whose} were {pp} {said}?"])
                    recents = [f"How many {P} {c.whose} have {_a('recent ' + dw)}, meaning {said}?"]
                    if pp:
                        recents.append(f"How many {P} {c.whose} were {pp} recently, {said}?")
                    question = lately(question, recents)
                    # Not beside a status: "appointments whose status is 'cancelled' will take place" contradicts.
                    if not set(c.columns[0][1].split("_")) & STATUS_TOKENS:
                        question = future(
                            question,
                            [
                                f"How many {P} {c.whose} will {ev} {said}?",
                                f"How many {P} {c.whose} will there be with {_some(dw)} {said}?",
                            ],
                        )
                    sql = f"SELECT COUNT(*) FROM {T} WHERE {c.sql} AND {where}"
                    cols, conds = [*c.columns, *col], (c.sql, where)
                    out.append(_Cand("date_range", "cutoff_where", t.name, sql, question, cols, conditions=conds))
                else:
                    question = _pick(
                        rng, [f"How many {P} have {_some(dw)} {said}?", f"Count the {P} whose {dw} {_is(dw)} {said}."]
                    )
                    question = past(question, [f"How many {P} were {pp} {said}?"])
                    recents = [
                        f"How many {P} have {_a('recent ' + dw)}, meaning {said}?",
                        f"Count the recent {P}: those whose {dw} {_is(dw)} {said}.",
                    ]
                    if pp:
                        recents.append(f"How many {P} were {pp} recently, {said}?")
                    question = lately(question, recents)
                    question = future(
                        question,
                        [f"How many {P} will {ev} {said}?", f"How many {P} will there be with {_some(dw)} {said}?"],
                    )
                    out.append(
                        _Cand(
                            "date_range",
                            "cutoff_count",
                            t.name,
                            f"SELECT COUNT(*) FROM {T} WHERE {where}",
                            question,
                            col,
                            conditions=(where,),
                        )
                    )
    return out


_SHAPE_BUILDERS = {
    "filter": _filter,
    "aggregate": _aggregate,
    "group_by": _group_by,
    "join": _join,
    "order_limit": _order_limit,
    "subquery": _subquery,
    "date_range": _date_range,
}


def _shape_key(sql: str) -> str:
    """The query with its literals, aggregate, comparison, and direction blanked: what stays fixed across versions."""
    sql = re.sub(r"'[^']*'", "?", sql)
    sql = re.sub(r"(?<![\w.])-?\d+(\.\d+)?(?![\w.])", "#", sql)
    sql = re.sub(r"\b(SUM|AVG|MIN|MAX)\(", "AGG(", sql)
    sql = re.sub(r" [<>] ", " CMP ", sql)
    return re.sub(r" (DESC|ASC) ", " DIR ", sql)


def _slots(design: _Design, schema_id: str, seed: int) -> dict[str, list[list[_Cand]]]:
    """Candidates per shape, each slot holding up to VERSIONS versions with different literals.

    Every template runs VERSIONS times with its own random generator; versions of one query
    (same template, same tables and columns) share a slot, in the order they were drawn.
    """
    slots: dict[str, dict[tuple[str, str], list[_Cand]]] = {shape: {} for shape in SHAPES}
    tables = {t.name: t for t in design.tables}
    for k in range(VERSIONS):
        rng = random.Random(f"{seed}:{schema_id}:answerable:{k}")
        for shape in SHAPES:
            for c in _SHAPE_BUILDERS[shape](design, rng):
                c.question = _possessive(c, tables)
                versions = slots[shape].setdefault((c.template, _shape_key(c.sql)), [])
                if all(v.sql != c.sql for v in versions):
                    versions.append(c)
    return {shape: list(by_key.values()) for shape, by_key in slots.items()}


def _spread(slots: list[list[_Cand]], rng: random.Random) -> list[list[_Cand]]:
    """Shuffle, then interleave by template so one template does not crowd out the others in a shape.

    Queries that add up a per-row limit (SUM(max_guests)) are dropped last, after the shuffle, so every
    other query keeps its place in the order.
    """
    rng.shuffle(slots)
    groups: dict[str, list[list[_Cand]]] = {}
    for slot in slots:
        groups.setdefault(slot[0].template, []).append(slot)
    order = list(groups)
    rng.shuffle(order)
    out = []
    while any(groups.values()):
        for key in order:
            if groups[key]:
                out.append(groups[key].pop(0))
    out = [[c for c in slot if not _SUMS_A_LIMIT.search(c.sql)] for slot in out]
    return [slot for slot in out if slot]


# ---------------------------------------------------------------- validation


def _trivial(rows: list[tuple]) -> bool:
    """One row holding only NULL or 0: an aggregate over nothing, or a count that found nothing."""
    return len(rows) == 1 and all(v is None or v == 0 for v in rows[0])


def _names_unique(t: _Table, paths: list[Path], cache: dict[str, bool]) -> bool:
    if t.name not in cache:
        cols = _names_sql(t)
        sql = f"SELECT COUNT(*) - (SELECT COUNT(*) FROM (SELECT DISTINCT {cols} FROM {q(t.name)})) FROM {q(t.name)}"
        cache[t.name] = all(r.status == "ok" and r.rows[0][0] == 0 for r in run_on_copies(paths, sql))
    return cache[t.name]


def without(sql: str, condition: str) -> str:
    """The query with one WHERE predicate or HAVING clause removed."""
    for old, new in (
        (f" WHERE {condition} AND ", " WHERE "),
        (f" AND {condition}", ""),
        (f" WHERE {condition}", ""),
        (f" HAVING {condition}", ""),
    ):
        # The condition must end where a clause ends, so "x > 5" never matches inside "x > 50".
        pattern = re.escape(old) + ("" if old.endswith(" ") else r"(?=$|[ )])")
        loose, n = re.subn(pattern, lambda _m, new=new: new, sql, count=1)
        if n:
            return loose
    raise ValueError(f"{condition!r} is not a condition of {sql!r}")


def _answer(rows: list[tuple]) -> Counter:
    """A result as a multiset of rows, floats rounded, for comparing two answers."""
    return Counter(tuple(round(v, 4) if isinstance(v, float) else v for v in row) for row in rows)


def _idle_condition(c: _Cand, paths: list[Path], results: list) -> str | None:
    """The first condition whose removal changes the answer on fewer than MIN_COPIES_CHANGED copies, if any.

    A model that ignored such a condition would match the gold answer on most copies and be scored correct.
    """
    for condition in c.conditions:
        loose = run_on_copies(paths, without(c.sql, condition))
        changed = sum(
            lo.status != "ok" or _answer(lo.rows) != _answer(r.rows) for r, lo in zip(results, loose, strict=True)
        )
        if changed < MIN_COPIES_CHANGED:
            return condition
    return None


# A boundary a question names: a column, or COUNT(*), compared with a number or a quoted date.
_COMPARISON = re.compile(r"(?<![\w\".])(COUNT\(\*\)|[\w\".]+) (>=|<=|>|<) (-?\d+(?:\.\d+)?(?![\w.])|'[^']*')")
_BETWEEN = re.compile(r"(?<![\w\".])([\w\".]+) BETWEEN ('[^']*') AND ('[^']*')")
_FLIP = {">": ">=", ">=": ">", "<": "<=", "<=": "<"}


def near_misses(sql: str) -> list[str]:
    """The query with one boundary moved by one step, once per boundary.

    `>` becomes `>=` and back, `<` becomes `<=` and back, and each end of a BETWEEN becomes exclusive.
    Averages and comparisons with a subquery are left alone: a group's average rarely lands exactly on a
    round cutoff, and no planted row can put it there.
    """
    out = []
    for m in _COMPARISON.finditer(sql):
        lhs, op, rhs = m.groups()
        out.append(f"{sql[: m.start()]}{lhs} {_FLIP[op]} {rhs}{sql[m.end() :]}")
    for m in _BETWEEN.finditer(sql):
        col, a, b = m.groups()
        for loose in (f"({col} > {a} AND {col} <= {b})", f"({col} >= {a} AND {col} < {b})"):
            out.append(f"{sql[: m.start()]}{loose}{sql[m.end() :]}")
    return out


def _blind_boundary(sql: str, paths: list[Path], results: list) -> str | None:
    """The first near miss that gives the gold answer on every copy, if any.

    A model that wrote `>=` for "more than" would then be scored correct, so the question cannot tell
    the two apart.
    """
    gold = [_answer(r.rows) for r in results]
    for loose in near_misses(sql):
        results_loose = run_on_copies(paths, loose)
        if all(lo.status == "ok" and _answer(lo.rows) == g for lo, g in zip(results_loose, gold, strict=True)):
            return loose
    return None


def _check(
    c: _Cand, paths: list[Path], tables: dict[str, _Table], unique: dict[str, bool], conditions: bool = True
) -> tuple[list[int] | None, str]:
    """Row counts per copy and "ok" if the candidate passes every check, else None and the check it failed.

    With `conditions` off, a candidate with an idle condition still passes, marked "idle", so a run can count them.
    """
    if not all(_names_unique(tables[name], paths, unique) for name in c.unique_names):
        return None, "names"
    results = run_on_copies(paths, c.sql)
    counts = []
    for r in results:
        if r.status != "ok" or not r.rows or _trivial(r.rows):
            return None, "empty"
        if (c.single_row and len(r.rows) != 1) or (c.limit is not None and len(r.rows) != c.limit):
            return None, "row_count"
        counts.append(len(r.rows))
    if c.tie_sql:
        for r in run_on_copies(paths, c.tie_sql):
            values = [row[0] for row in r.rows or []]
            if r.status != "ok" or len(set(values)) != len(values):
                return None, "tie"
    # The condition check comes before the 2 newer ones, so a run with `conditions` off still counts every idle one.
    if c.conditions and _idle_condition(c, paths, results):
        return (None, "condition") if conditions else (counts, "idle")
    answers = [_answer(r.rows) for r in results]
    if all(a == answers[0] for a in answers[1:]):
        return None, "constant"
    if _blind_boundary(c.sql, paths, results):
        return None, "boundary"
    return counts, "ok"


def _validate(c: _Cand, paths: list[Path], tables: dict[str, _Table], unique: dict[str, bool]) -> list[int] | None:
    """Row counts per copy if the candidate passes every check, else None."""
    return _check(c, paths, tables, unique)[0]


# ---------------------------------------------------------------- the entry point


def _record(schema: dict, number: int, c: _Cand, counts: list[int]) -> dict:
    seen, columns = set(), []
    for table, column in c.columns:
        if (table, column) not in seen:
            seen.add((table, column))
            columns.append({"table": table, "column": column})
    return {
        "question_id": f"{schema['schema_id']}__a{number:03d}",
        "schema_id": schema["schema_id"],
        "family": schema["family"],
        "topic": schema["topic"],
        "kind": "answerable",
        "question": c.question,
        "gold_sql": c.sql,
        "shape": c.shape,
        "template": f"{c.shape}/{c.template}",
        "difficulty": c.difficulty,
        "columns_used": columns,
        "hidden_columns": [],
        "decline_subtype": None,
        "decline_reason": None,
        "source_question_id": None,
        "gold_row_counts": counts,
    }


def answerable_questions(schema: dict, paths: list[Path], seed: int = 0, target: int = DEFAULT_TARGET) -> list[dict]:
    """Up to `target` validated answerable records for one design, spread across the 7 shapes."""
    return generate(schema, paths, seed, target)[0]


def generate(
    schema: dict, paths: list[Path], seed: int = 0, target: int = DEFAULT_TARGET, check_conditions: bool = True
) -> tuple[list[dict], Counter]:
    """The records, and a count of every version tried by outcome: "ok", or the check it failed.

    With `check_conditions` off, kept records with an idle condition are counted as "idle" instead of rejected.
    """
    rng = random.Random(f"{seed}:{schema['schema_id']}:answerable")
    design = _Design(schema)
    tables = {t.name: t for t in design.tables}
    slots = _slots(design, schema["schema_id"], seed)
    pools = {shape: _spread(slots[shape], rng) for shape in SHAPES}
    order = list(SHAPES)
    rng.shuffle(order)

    kept: list[tuple[_Cand, list[int]]] = []
    seen_sql: set[str] = set()
    seen_question: set[str] = set()
    failures, outcomes = Counter(), Counter()
    unique: dict[str, bool] = {}
    while len(kept) < target and any(pools[s] and failures[s] < MAX_FAILURES_PER_SHAPE for s in order):
        for shape in order:
            # Take the next slot of this shape with a version that passes, if any.
            while len(kept) < target and pools[shape] and failures[shape] < MAX_FAILURES_PER_SHAPE:
                found = None
                for c in pools[shape].pop(0):
                    if c.sql in seen_sql or c.question in seen_question:
                        continue
                    counts, outcome = _check(c, paths, tables, unique, check_conditions)
                    outcomes[outcome] += 1
                    if counts is not None:
                        found = (c, counts)
                        break
                if found is None:
                    failures[shape] += 1
                    continue
                seen_sql.add(found[0].sql)
                seen_question.add(found[0].question)
                kept.append(found)
                break
    records = [_record(schema, i, c, counts) for i, (c, counts) in enumerate(kept, start=1)]
    return records, outcomes


# ---------------------------------------------------------------- summary run


def _slowest_ms(sql: str, paths: list[Path]) -> float:
    worst = 0.0
    for p in paths:
        start = time.perf_counter()
        run_readonly(p, sql)
        worst = max(worst, (time.perf_counter() - start) * 1000)
    return worst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write answerable questions for every design and print a summary.")
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT, help="folder holding the designs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--out", type=Path, help="optional JSONL file for the records")
    parser.add_argument(
        "--no-condition-check",
        action="store_true",
        help="keep queries with an idle condition, and count them (to measure the check)",
    )
    args = parser.parse_args(argv)

    records, short, slowest, outcomes = [], [], (0.0, ""), Counter()
    for schema_file in sorted(args.root.glob("*/schema.json")):
        schema = json.loads(schema_file.read_text(encoding="utf-8"))
        paths = copy_paths(schema_file.parent)
        if not all(p.exists() for p in paths):
            continue
        found, tried = generate(schema, paths, args.seed, args.target, not args.no_condition_check)
        outcomes += tried
        if len(found) < args.target:
            short.append((schema["schema_id"], len(found)))
        for r in found:
            ms = _slowest_ms(r["gold_sql"], paths)
            if ms > slowest[0]:
                slowest = (ms, r["question_id"])
        records.extend(found)

    print(f"{len(records)} records from {len(records) and len({r['schema_id'] for r in records})} designs")
    print("by shape: " + ", ".join(f"{s} {n}" for s, n in Counter(r["shape"] for r in records).most_common()))
    print("by difficulty: " + ", ".join(f"{s} {n}" for s, n in Counter(r["difficulty"] for r in records).most_common()))
    print(f"designs short of {args.target}: {len(short)} {short[:10]}")
    print(f"slowest gold query: {slowest[0]:.1f} ms ({slowest[1]})")
    print("versions tried, by outcome: " + ", ".join(f"{k} {n}" for k, n in outcomes.most_common()))
    if args.out:
        with args.out.open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
