"""Write the questions a model should decline, for each design (plan step 1.5).

The model must learn when not to answer. I write 3 kinds of questions it should
decline, each with a subtype and a one-line reason, following TrustSQL's
taxonomy (results/external_data.md) plus an ambiguous kind TrustSQL lacks:

    unanswerable   hidden_column       an answerable question, shown with a schema that lacks
                                       a column its gold query reads
                   missing_attribute   asks about an attribute the design never had, such as
                                       patients' blood type
    ambiguous      undefined_metric    "Which clinic performs best?" when the table offers 2 or
                                       more measures and nothing says which one "best" means
                   vague_reference     "Which accounts were opened recently?": a cutoff with
                                       no defined value
                   ambiguous_column    "What is the score of each game?" when the table has both
                                       home_score and away_score: a plain question whose
                                       attribute word fits 2 or more columns, so only the schema
                                       shows it is ambiguous
    out_of_scope   action              a request to do something, not read data: email, delete
                   forecast            the future, which the database cannot hold
                   analysis            clustering, causes, predictive models, written summaries
                   outside_knowledge   real-world facts about values in the database

Every question uses the design's own table and column words, so it reads like a
plausible request to that database rather than an obvious outlier.

Rules
-----
- Hidden columns are never keys. From the source question's columns_used I hide
  the column the question names most clearly; a name column counts only if the
  question names it, because a name used just for display can be swapped for an
  ID and leave the question answerable.
- A missing attribute must be truly absent: none of its stems may appear in any
  table or column name of the design, so it cannot be read or counted from
  another table either.
- A forecast asks about amounts that dated events add up to, such as sales or
  claims, never a standing figure such as a budget, a capacity, or a list
  price: next month's total budget is just today's.
- Amounts: about 0.43 decline records per answerable record, so declines are
  about 30% of the mix, split evenly across the 3 kinds and spread across
  subtypes. A subtype a design cannot support is skipped and its share goes to
  the kind's other subtypes. No 2 records share a question text, and only a
  hidden_column record may repeat an answerable question's text.

Each design's random generator is seeded from the seed and the design's ID, so
the same input always gives the same records.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

from data.generator.questions import (
    COMPOUND_UNITS,
    NO_SUM_TOKENS,
    UNITS,
    _is_participle,
    article,
    cat_words,
    column_words,
    count_words,
    date_words,
    num_words,
    plural_words,
    singular_word,
    words,
)

DECLINE_RATIO = 0.43  # 0.43 declines per answerable is 30% of the mix
KINDS = ("unanswerable", "ambiguous", "out_of_scope")
PREFIX = {"unanswerable": "u", "ambiguous": "m", "out_of_scope": "o"}
SUBTYPES = {
    "unanswerable": ("hidden_column", "missing_attribute"),
    "ambiguous": ("undefined_metric", "vague_reference", "ambiguous_column"),
    "out_of_scope": ("action", "forecast", "analysis", "outside_knowledge"),
}
# Subtypes only some designs can support; a design without one draws its kind's other subtypes exactly as
# if it did not exist, so designs without it keep the same records.
SCHEMA_DEPENDENT = frozenset({"ambiguous_column"})
KEY_ROLES = frozenset({"id", "fk"})
NAME_ROLES = frozenset({"entity_name", "first_name", "last_name"})

# ---------------------------------------------------------------- English helpers

MEMBER_NOUNS = {"staff", "crew", "personnel", "talent"}
SAME_PLURAL = {"aircraft", "series", "species"}
PIECE_NOUNS = {"equipment", "machinery"}
# Numbers that label a row rather than measure it.
LABEL_TOKENS = {
    "number",
    "year",
    "sequence",
    "round",
    "pick",
    "season",
    "quarter",
    "floor",
    "code",
    "position",
    "rank",
    "level",
    "latitude",
    "longitude",
    "slot",
    "placement",
}
MONEY_TOKENS = {
    "cost",
    "price",
    "fee",
    "amount",
    "revenue",
    "salary",
    "wage",
    "budget",
    "premium",
    "rent",
    "fare",
    "payment",
    "charge",
    "income",
    "spend",
    "earnings",
    "payout",
    "capex",
    "principal",
    "balance",
    "valuation",
    "deposit",
    "royalty",
    "bonus",
    "tip",
    "payroll",
    "receipts",
    "sales",
    "winnings",
}
SIZE_TOKENS = {
    "capacity",
    "area",
    "volume",
    "tonnes",
    "tons",
    "size",
    "weight",
    "length",
    "acreage",
    "acres",
    "hectares",
    "population",
    "depth",
    "diameter",
}
# Events whose "best" is really "worst".
NEGATIVE_HEADS = {
    "incident",
    "outage",
    "spill",
    "break",
    "failure",
    "accident",
    "recall",
    "complaint",
    "fault",
    "closure",
    "violation",
    "outbreak",
    "wildfire",
    "drought",
    "delay",
    "injury",
    "defect",
    "warning",
    "correction",
    "erratum",
    "loss",
}
# Tables of measurements, not things that succeed or fail: "Which token price was the most successful?" has no
# subject to judge.
MEASUREMENT_HEADS = {
    "price",
    "reading",
    "measurement",
    "observation",
    "quote",
    "sample",
    "snapshot",
    "stat",
    "statistic",
    "metric",
    "history",
    "rate",
    "level",
    "log",
}
# Standing figures of an entity, not amounts that dated events add up to: a forecast of next month's total
# budget is just today's total. Forecasts skip columns with these words.
STANDING_TOKENS = {
    "budget",
    "capacity",
    "limit",
    "cap",
    "max",
    "min",
    "maximum",
    "minimum",
    "target",
    "goal",
    "salary",
    "wage",
    "rent",
    "balance",
    "valuation",
    "worth",
    "population",
    "size",
    "rate",
    "list",
    "base",
    "unit",
    "retail",
    "menu",
    "shelf",
    "sticker",
    "asking",
    "msrp",
    "per",
    "power",
    "nameplate",
    "rated",
    "mw",
    "voltage",
    "kv",
    "depth",
    "area",
    "height",
    "width",
    "diameter",
    "circumference",
    "perimeter",
    "elevation",
    "altitude",
}
# Amounts that add up over events, so "the total ... next month" means something: money, counts, quantities.
ACCUMULATING_TOKENS = {"quantity", "volume", "tonnes", "weight", "energy", "output", "generation", "mwh", "kwh"}
PARTICIPLES = {
    "hire": "hired",
    "join": "joined",
    "open": "opened",
    "close": "closed",
    "launch": "launched",
    "install": "installed",
    "purchase": "purchased",
    "publication": "published",
    "registration": "registered",
    "enrollment": "enrolled",
    "admission": "admitted",
    "admit": "admitted",
    "signing": "signed",
    "build": "built",
    "built": "built",
    "acquisition": "acquired",
    "activation": "activated",
    "completion": "completed",
    "deployment": "deployed",
    "move": "moved",
    "sold": "sold",
    "diagnosis": "diagnosed",
    "inception": "started",
    "start": "started",
}
# Verbs that take no passive: "Which supporters joined recently?", not "were joined".
INTRANSITIVE = {"joined", "subscribed", "occurred", "arrived", "departed", "debuted", "retired", "failed"}
TEAMS = ("finance team", "operations team", "management team", "regional managers", "audit committee")
PERIODS = ("month", "quarter", "year")


def _a(phrase: str) -> str:
    return f"{article(phrase)} {phrase}"


def _of(word: str, phrase: str) -> str:
    """'total' + 'prize pool' -> 'total prize pool', but never 'total total prize pool' or 'average mean ...'."""
    first = phrase.split(" ")[0]
    return phrase if first == word or (word == "average" and first == "mean") else f"{word} {phrase}"


def _is_plural_phrase(phrase: str) -> bool:
    """'total hectares' is plural; 'capacity (MW)', 'status', and 'number of pages' are not. A bracketed unit
    is ignored, and so is what follows 'of', 'per', or 'in'."""
    core = re.split(r" (?:of|per|in) ", phrase.split(" (")[0])[0]
    last = core.split(" ")[-1]
    return last.endswith("s") and not last.endswith(("ss", "us", "is"))


def _adj(adj: str, phrase: str) -> str:
    """An adjective before a column phrase, with 'a' or 'an' only when the phrase is singular:
    'a high capacity (MW)', 'an old opened date', but 'high total hectares'."""
    return f"{adj} {phrase}" if _is_plural_phrase(phrase) else _a(f"{adj} {phrase}")


def _say(value: str) -> str:
    """A category value quoted as data, the way the answerable questions write it."""
    return f'"{value}"' if "'" in value else f"'{value}'"


def _tokens(name: str) -> list[str]:
    return name.lower().split("_")


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def nouns(table_name: str) -> tuple[str, str]:
    """A table name as a singular and a plural noun: 'funding_awards' -> ('funding award', 'funding awards')."""
    tokens = table_name.split("_")
    head, last = tokens[:-1], tokens[-1]
    full = words(table_name)
    if last in MEMBER_NOUNS:
        return f"{full} member", f"{full} members"
    if last in SAME_PLURAL:
        return full, full
    if last in PIECE_NOUNS:
        return f"piece of {full}", f"pieces of {full}"
    if last.endswith("s") and not last.endswith(("ss", "us", "is")) or last in ("errata", "lps", "skus", "atms"):
        sing = singular_word(last)
        return (f"{words('_'.join(head))} {words(sing)}" if head else words(sing)), full
    return f"{full} record", f"{full} records"


def head_noun(table_name: str) -> str:
    """The singular last word of a table name, used to look up attributes: 'power_plants' -> 'plant'."""
    return singular_word(table_name.split("_")[-1])


def _is_person(table: dict) -> bool:
    return any(c["role"] == "first_name" for c in table["columns"])


def _is_named(table: dict) -> bool:
    return any(c["role"] in NAME_ROLES for c in table["columns"])


def _measures(table: dict) -> list[dict]:
    """Number columns that measure something, not labels such as a jersey number or a year."""
    return [c for c in table["columns"] if c["role"] == "number" and not LABEL_TOKENS & set(_tokens(c["name"]))]


def _year_numbers(table: dict) -> list[dict]:
    return [c for c in table["columns"] if c["role"] == "number" and "year" in _tokens(c["name"])]


def _categories(table: dict) -> list[dict]:
    return [c for c in table["columns"] if c["role"] == "category" and c.get("values")]


def _dates(table: dict) -> list[dict]:
    return [c for c in table["columns"] if c["role"] == "date"]


def _is_money(col: dict) -> bool:
    toks = set(_tokens(col["name"]))
    return bool(toks & MONEY_TOKENS) and not toks & {"pct", "percent", "rate", "ratio", "share", "split"}


def _years(col: dict) -> list[int]:
    """The full years inside a date column's range."""
    lo, hi = int(str(col.get("min", "2020"))[:4]), int(str(col.get("max", "2024"))[:4])
    return list(range(lo + 1, hi)) or [lo]


# ---------------------------------------------------------------- the design


@dataclass(frozen=True)
class _Cand:
    question: str
    reason: str
    group: str  # the table it is about; picks are spread across groups
    hidden: tuple[tuple[str, str], ...] = ()
    source: dict | None = None


class _Design:
    def __init__(self, schema: dict, rng: random.Random):
        self.schema = schema
        self.rng = rng
        self.family = schema.get("family", "")
        self.tables = schema["tables"]
        self.by_name = {t["name"]: t for t in self.tables}
        self.columns = {(t["name"], c["name"]): c for t in self.tables for c in t["columns"]}
        self.children: dict[str, list[dict]] = defaultdict(list)
        for t in self.tables:
            for c in t["columns"]:
                if c["role"] == "fk" and c["references"]["table"] != t["name"]:
                    if t not in self.children[c["references"]["table"]]:
                        self.children[c["references"]["table"]].append(t)
        self.names = [t["name"] for t in self.tables] + [c["name"] for t in self.tables for c in t["columns"]]

    def value(self, col: dict) -> str:
        return self.rng.choice(col["values"])


# ---------------------------------------------------------------- unanswerable: hidden column


MENTION_SKIP = {"date", "per", "the", "and"}
# Words a column phrase adds that say nothing about which column it is: "number of", "start date", "flag".
PHRASE_SKIP = {"number", "time", "type", "length", "start", "first", "flag", "total", "average", "maximum", "minimum"}


def _question_words(question: str) -> set[str]:
    found = set(re.findall(r"[a-z0-9]+", question.lower()))
    return found | {singular_word(w) for w in found}


def _mention(question: str, col: dict) -> int:
    """How clearly the question names this column: 3 fully, 2 partly, 0 not at all.

    The column counts as named by its own name's words or by the phrase questions use for it
    (paid_with is asked about as "payment method").
    """
    qwords = _question_words(question)
    score = 0
    phrase = re.findall(r"[a-z0-9]+", column_words(col).lower())
    for words_, skip in ((_tokens(col["name"]), MENTION_SKIP), (phrase, MENTION_SKIP | PHRASE_SKIP)):
        toks = [t for t in words_ if len(t) > 2 and t not in skip]
        hits = [t in qwords or singular_word(t) in qwords for t in toks]
        score = max(score, 3 if hits and all(hits) else 2 if any(hits) else 0)
    low = question.lower()
    if any(str(v).lower() in low for v in col.get("values") or ()):
        score = 3
    return score


def _hidden_column(d: _Design, answerable: list[dict]) -> list[_Cand]:
    out = []
    for rec in answerable:
        options = []
        for used in rec.get("columns_used") or ():
            col = d.columns.get((used.get("table"), used.get("column")))
            if col is None or col["role"] in KEY_ROLES:
                continue
            score = _mention(rec["question"], col)
            if col["role"] in NAME_ROLES:
                if score < 2:
                    continue  # a display-only name can be replaced by an ID
            else:
                score += 1
            options.append((score, used["table"], col))
        if not options:
            continue
        best = max(s for s, _, _ in options)
        _, table, col = d.rng.choice([o for o in options if o[0] == best])
        sing, _ = nouns(table)
        reason = f"the schema has no column for the {sing}'s {column_words(col)}"
        out.append(_Cand(rec["question"], reason, table, ((table, col["name"]),), rec))
    return out


# ---------------------------------------------------------------- unanswerable: missing attribute


class Attr(NamedTuple):
    """An attribute a table could plausibly have. kind is text, number, category, or flag.

    For a flag, phrase is a plural verb phrase ("have a swimming pool"). stems are
    the name fragments that would mean the design already holds the attribute; the
    content words of the phrase are added to them.
    """

    phrase: str
    kind: str
    stems: tuple[str, ...] = ()
    values: tuple[str, ...] = ()


def _at(phrase: str, kind: str, stems: tuple[str, ...] = (), values: tuple[str, ...] = ()) -> Attr:
    return Attr(phrase, kind, stems, values)


PHRASE_FILLER = {
    "per",
    "and",
    "the",
    "for",
    "new",
    "has",
    "are",
    "number",
    "name",
    "date",
    "type",
    "level",
    "rate",
    "count",
    "total",
    "annual",
    "average",
    "year",
    "years",
    "time",
    "value",
    "each",
    "their",
    "have",
    "with",
    "from",
    "main",
    "usual",
    "typical",
    "current",
    "known",
    "allow",
    "offer",
    "accept",
    "belong",
    "include",
    "person",
    "minutes",
}

# People.
_EMAIL = _at("email address", "text", ("email", "mail"))
_PHONE = _at("phone number", "text", ("phone", "mobile", "contact"))
_HOME_ADDRESS = _at("home address", "text", ("address", "street", "zip", "postal", "residence"))
_BIRTH = _at("date of birth", "text", ("birth", "dob", "age", "born"))
_LANGUAGE = _at("preferred language", "category", ("language", "lang"), ("English", "Spanish", "French", "Mandarin"))
_EMERGENCY = _at("emergency contact", "text", ("emergency", "contact", "next_of_kin"))
PERSON_GENERIC = (_EMAIL, _PHONE, _HOME_ADDRESS, _BIRTH, _LANGUAGE, _EMERGENCY)

_SALARY = _at("annual salary", "number", ("salary", "wage", "pay", "compensation", "earning", "income"))
_EXPERIENCE = _at("years of experience", "number", ("experience", "seniority", "career"))
_UNION = _at("belong to a labor union", "flag", ("union",))
_LICENSE = _at("license number", "text", ("license", "licence", "cdl", "permit", "credential"))
_VIOLATIONS = _at("number of traffic violations", "number", ("violation", "ticket", "citation", "traffic"))
_FLIGHT_HOURS = _at("total flight hours", "number", ("flight", "hours"))
_MED_SCHOOL = _at("medical school", "text", ("school", "educat", "degree", "university", "college"))
_BOARD = _at("board certification", "text", ("board", "certif", "credential"))
_PRACTICE_YEARS = _at("years in practice", "number", ("experience", "practice", "career", "since"))
_DEGREE = _at("highest degree", "category", ("degree", "educat"), ("bachelor's", "master's", "PhD"))
_HINDEX = _at("h-index", "number", ("index", "citation"))
_BLOOD = _at("blood type", "category", ("blood",), ("A positive", "O negative", "B positive", "AB negative"))
_INSURER = _at("insurance provider", "text", ("insur", "payer", "coverage"))
_ALLERGIES = _at("known allergies", "text", ("allerg",))
_DIET_RESTRICT = _at("dietary restrictions", "text", ("diet", "meal", "food"))
_LOYALTY = _at("loyalty points balance", "number", ("loyalty", "point", "reward"))
_INCOME = _at("annual income", "number", ("income", "salary", "earning", "wage"))
_CONTACT_PREF = _at(
    "preferred contact method", "category", ("contact", "channel", "prefer"), ("email", "phone", "text message", "mail")
)
_CREDIT = _at("credit score", "number", ("credit", "fico", "score"))
_EMPLOYER = _at("employer name", "text", ("employ", "company", "occupation", "job"))
_NET_WORTH = _at("net worth", "number", ("worth", "wealth", "asset"))
_PASSPORT = _at(
    "passport country",
    "category",
    ("passport", "country", "nation", "citizen"),
    ("United States", "Canada", "Mexico", "United Kingdom"),
)
_DIET = _at(
    "dietary preference",
    "category",
    ("diet", "vegetarian", "vegan", "meal", "food"),
    ("vegetarian", "vegan", "halal", "gluten-free"),
)
_DEVICE = _at("device type", "category", ("device", "platform"), ("iPhone", "Android phone", "desktop", "tablet"))
_FAV_PLAYER = _at("favorite player", "text", ("favorite", "favourite", "player"))
_FOLLOWERS = _at("number of social media followers", "number", ("follower", "social", "fans"))
_LIT_AGENT = _at("literary agent", "text", ("agent",))
_HOMETOWN = _at("hometown", "text", ("hometown", "home", "city", "origin", "birth"))
_HEIGHT = _at("height", "number", ("height",))
_JERSEY = _at("jersey number", "number", ("jersey", "shirt"))
_COMMISSION = _at("commission rate", "number", ("commission",))
_CERT_LEVEL = _at(
    "certification level", "category", ("certif", "level", "credential"), ("level 1", "level 2", "level 3")
)
_HOURLY = _at("hourly rate", "number", ("hourly", "rate", "fee", "pay", "wage", "salary"))

PERSON_LEX: dict[str, tuple[Attr, ...]] = {
    **dict.fromkeys(("patient", "resident"), (_BLOOD, _INSURER, _ALLERGIES, _DIET_RESTRICT)),
    **dict.fromkeys(
        (
            "employee",
            "staff",
            "worker",
            "technician",
            "farmhand",
            "associate",
            "personnel",
            "crew",
            "crew_member",
            "mechanic",
            "warden",
            "ranger",
            "responder",
            "operator",
            "health_worker",
        ),
        (_SALARY, _EXPERIENCE, _UNION),
    ),
    **dict.fromkeys(("driver", "courier"), (_LICENSE, _VIOLATIONS, _EXPERIENCE)),
    "pilot": (_FLIGHT_HOURS, _LICENSE, _EXPERIENCE),
    **dict.fromkeys(
        (
            "doctor",
            "physician",
            "surgeon",
            "dentist",
            "vet",
            "veterinarian",
            "therapist",
            "provider",
            "clinician",
            "hygienist",
        ),
        (_MED_SCHOOL, _BOARD, _PRACTICE_YEARS),
    ),
    **dict.fromkeys(("scientist", "researcher"), (_DEGREE, _HINDEX, _EXPERIENCE)),
    **dict.fromkeys(
        ("customer", "client", "shopper", "consumer", "buyer", "ticket_buyer"), (_LOYALTY, _INCOME, _CONTACT_PREF)
    ),
    **dict.fromkeys(
        ("borrower", "applicant", "policyholder", "tenant", "renter", "homeowner"), (_CREDIT, _INCOME, _EMPLOYER)
    ),
    **dict.fromkeys(
        ("investor", "founder", "backer", "supporter", "participant", "beneficiary", "partner", "plan_member"),
        (_NET_WORTH, _INCOME, _EMPLOYER),
    ),
    **dict.fromkeys(("guest", "traveler", "passenger", "rider", "visitor", "park_visitor"), (_PASSPORT, _DIET)),
    **dict.fromkeys(("reader", "subscriber", "user", "member"), (_DEVICE, _INCOME, _CONTACT_PREF)),
    "fan": (_FAV_PLAYER, _DEVICE, _INCOME),
    **dict.fromkeys(("player", "pro_player", "athlete"), (_HEIGHT, _JERSEY, _SALARY)),
    **dict.fromkeys(("author", "writer"), (_LIT_AGENT, _FOLLOWERS, _HOMETOWN)),
    **dict.fromkeys(
        ("songwriter", "journalist", "reporter", "artist", "performer", "creator", "talent"), (_FOLLOWERS, _HOMETOWN)
    ),
    **dict.fromkeys(
        ("agent", "realtor", "broker", "advisor", "adjuster", "underwriter", "loan_officer", "financial_advisor"),
        (_COMMISSION, _LICENSE, _EXPERIENCE),
    ),
    **dict.fromkeys(("coach", "trainer", "instructor", "guide", "tour_guide"), (_CERT_LEVEL, _HOURLY, _EXPERIENCE)),
}

# Organizations and places.
_CEO = _at("CEO's name", "text", ("ceo", "chief", "executive", "president"))
_WEBSITE = _at("website address", "text", ("website", "url", "domain", "web"))
_HEADCOUNT = _at("number of employees", "number", ("employee", "headcount", "staff", "worker", "personnel"))
_FOUNDED = _at("year founded", "number", ("found", "establish", "incorporat", "inception"))
_TICKER = _at("stock ticker symbol", "text", ("ticker", "symbol", "listed", "exchange", "public"))
_HQ_ADDRESS = _at("headquarters address", "text", ("address", "headquarter", "hq", "street"))
_CREDIT_RATING = _at("credit rating", "category", ("credit", "rating"), ("AAA", "AA", "A", "BBB"))
ORG_GENERIC = (_CEO, _WEBSITE, _HEADCOUNT, _FOUNDED, _TICKER, _HQ_ADDRESS, _CREDIT_RATING)

_STREET = _at("street address", "text", ("address", "street", "zip", "postal"))
_PLACE_PHONE = _at("phone number", "text", ("phone", "contact"))
_OPENING = _at("opening hours", "text", ("opening", "open_24", "hours_of"))
_PARKING = _at("number of parking spaces", "number", ("parking", "car_park"))
_MANAGER = _at("manager's name", "text", ("manager", "management", "managed", "director", "head"))
_YEAR_BUILT = _at("year built", "number", ("built", "build", "construct", "opened", "commission", "established"))
_WHEELCHAIR = _at("are wheelchair accessible", "flag", ("wheelchair", "access"))
PLACE_GENERIC = (_STREET, _PLACE_PHONE, _OPENING, _PARKING, _MANAGER, _YEAR_BUILT, _WHEELCHAIR)
SITE_GENERIC = (_STREET, _MANAGER, _YEAR_BUILT)

_POOL = _at("have a swimming pool", "flag", ("pool", "swim"))
_CHECK_IN = _at("check-in time", "text", ("check_in", "checkin", "check"))
_SEATING = _at("seating capacity", "number", ("seat", "capacity", "cover"))
_OUTDOOR = _at("offer outdoor seating", "flag", ("outdoor", "patio"))
_CHEF = _at("head chef", "text", ("chef", "cook"))
_ICU = _at("number of ICU beds", "number", ("icu", "bed"))
_TRAUMA = _at("trauma center level", "category", ("trauma",), ("Level I", "Level II", "Level III"))
_NEW_PATIENTS = _at("accept new patients", "flag", ("new_patient", "accept"))
_ADMISSION = _at("admission price", "number", ("admission", "fee", "price", "ticket", "free"))
_GALLERIES = _at("number of galleries", "number", ("galler",))
_RUNWAYS = _at("number of runways", "number", ("runway",))
_IATA = _at("IATA code", "text", ("iata", "code"))
_BERTHS = _at("number of berths", "number", ("berth",))
_DRAFT = _at("maximum ship draft", "number", ("draft",))
_ENTRANCE_FEE = _at("entrance fee", "number", ("entrance", "fee", "admission", "price", "free"))
_DOGS = _at("allow dogs", "flag", ("dog", "pet"))
_DOCKS = _at("number of loading docks", "number", ("dock", "bay"))
_FLOOR_AREA = _at("floor area", "number", ("area", "sqft", "square", "floor", "size"))
_CHECKOUTS = _at("number of checkout lanes", "number", ("checkout", "lane", "register"))
_ORGANIC = _at("are certified organic", "flag", ("organic", "certif"))
_SAFETY_CERT = _at("safety certification", "text", ("certif", "safety"))
_RAINFALL = _at("average annual rainfall", "number", ("rain", "precip"))
_ELEVATION = _at("elevation", "number", ("elevation", "altitude", "height"))
_MEDIAN_INCOME = _at("median household income", "number", ("income", "household"))
_UNEMPLOYMENT = _at("unemployment rate", "number", ("unemploy", "employ"))
_SOIL_PH = _at("soil pH", "number", ("soil", "ph"))
_IRRIGATED = _at("are irrigated", "flag", ("irrigat",))
_DEPT_HEAD = _at("department head", "text", ("head", "manager", "director", "lead", "chief"))
_DEPT_BUDGET = _at("annual budget", "number", ("budget",))
_STADIUM = _at("home stadium", "text", ("stadium", "venue", "home", "arena"))
_HEAD_COACH = _at("head coach", "text", ("coach",))

# Things.
_WEIGHT = _at("weight", "number", ("weight", "kg", "gram", "lb", "mass"))
_ORIGIN = _at("country of origin", "category", ("origin", "country", "made"), ("China", "Vietnam", "Mexico", "Italy"))
_BARCODE = _at("barcode", "text", ("barcode", "upc", "ean", "sku", "gtin"))
_WARRANTY = _at("warranty length", "number", ("warrant",))
_FABRIC = _at("fabric", "category", ("fabric", "material", "cotton"), ("cotton", "polyester", "wool", "linen"))
_CARE = _at("care instructions", "text", ("care", "wash"))
_SHELF_LIFE = _at("shelf life", "number", ("shelf", "expir", "life"))
_STORAGE_TEMP = _at("storage temperature", "number", ("storage", "temperature", "celsius", "temp"))
_DOSAGE_FORM = _at(
    "dosage form", "category", ("dosage", "dose_form", "product_form"), ("tablet", "capsule", "injection")
)
_ACTIVE = _at("active ingredient", "text", ("ingredient", "active", "substance", "compound"))
_BATTERY = _at("battery life", "number", ("battery",))
_SERIAL = _at("serial number", "text", ("serial",))
_COLOR = _at("color", "category", ("color", "colour", "paint"), ("white", "black", "silver", "red"))
_PLATE = _at("license plate number", "text", ("plate", "registration", "license", "licence", "tail", "vin"))
_FUEL_ECONOMY = _at("fuel economy", "number", ("fuel", "mpg", "efficien", "economy", "consumption"))
_SEATS = _at("number of seats", "number", ("seat", "capacity", "passenger"))
_LAST_SERVICE = _at("last service date", "text", ("service", "maintenance", "repair", "inspect", "overhaul"))
_TONNAGE = _at("gross tonnage", "number", ("tonnage", "gross", "dwt", "ton"))
_CALL_SIGN = _at("call sign", "text", ("call_sign", "callsign", "call"))
_TOP_SPEED = _at("top speed", "number", ("speed", "mph", "kmh"))
_HORSEPOWER = _at("horsepower", "number", ("horsepower", "hp", "power"))
_CALORIES = _at("calorie count", "number", ("calor", "kcal"))
_SPICE = _at("spice level", "category", ("spice", "spicy", "heat"), ("mild", "medium", "hot"))
_ALLERGENS = _at("allergens", "text", ("allerg",))
_PAGES = _at("page count", "number", ("page",))
_ISBN = _at("ISBN", "text", ("isbn",))
_TRACKS = _at("number of tracks", "number", ("track",))
_TEMPO = _at("tempo in beats per minute", "number", ("tempo", "bpm"))
_LENGTH_SECONDS = _at("length in seconds", "number", ("length", "duration", "second", "minute", "runtime"))
_AGE_RATING = _at("age rating", "category", ("rating", "age", "esrb", "pegi"), ("E", "T", "M"))
_RUNTIME = _at("runtime in minutes", "number", ("runtime", "length", "duration", "minute"))
_DIRECTOR = _at("director", "text", ("director", "direct"))
_PROD_BUDGET = _at("production budget", "number", ("budget", "cost"))
_WORD_COUNT = _at("word count", "number", ("word", "length", "char"))
_BYLINE = _at("author's name", "text", ("author", "writer", "byline", "journalist", "reporter"))
_DIMENSIONS = _at("dimensions", "text", ("dimension", "height", "width", "size"))
_INSURED = _at("insured value", "number", ("insur",))
_EXPENSE_RATIO = _at("expense ratio", "number", ("expense", "ratio"))
_FUND_MANAGER = _at("fund manager's name", "text", ("manager",))
_MORNINGSTAR = _at("Morningstar rating", "number", ("morningstar", "rating", "star"))
_DIVIDEND = _at("dividend yield", "number", ("dividend", "yield"))
_MAX_SUPPLY = _at("maximum supply", "number", ("supply", "max"))
_AUDIT_FIRM = _at("audit firm", "text", ("audit",))
_DEDUCTIBLE = _at("deductible", "number", ("deductible",))
_MONTHLY_PREMIUM = _at("monthly premium", "number", ("premium", "price", "cost", "fee"))
_EXPIRY = _at("expiry date", "text", ("expir", "valid", "end"))
_MAX_DISCOUNT = _at("maximum discount", "number", ("discount", "percent", "off", "max"))
_PROJECT_MANAGER = _at("project manager", "text", ("manager", "lead", "owner", "principal"))
_PROJECT_BUDGET = _at("budget", "number", ("budget", "cost", "amount", "fund"))
_AUDIENCE = _at("target audience", "text", ("audience", "target", "age"))
_TICKET_PRICE = _at("ticket price", "number", ("ticket", "price", "fee", "admission"))
_SPONSOR = _at("main sponsor", "text", ("sponsor",))
_GROUP_SIZE = _at("maximum group size", "number", ("group", "size", "max", "capacity"))
_CANCEL_POLICY = _at("cancellation policy", "text", ("cancel", "policy", "refund"))
_ICD = _at("ICD-10 code", "text", ("icd", "code"))
_RECOVERY = _at("typical recovery time", "number", ("recovery", "duration", "days"))
_CONTAGIOUS = _at("are contagious", "flag", ("contagio", "infect", "communicable", "notifiable"))
_SUCCESS = _at("success rate", "number", ("success", "outcome"))
_DURATION = _at("duration in minutes", "number", ("duration", "minute", "hour", "length", "time"))
_LIFESPAN = _at("average lifespan", "number", ("lifespan", "life", "age"))
_CONSERVATION = _at(
    "conservation status",
    "category",
    ("conservation", "status", "iucn", "endanger"),
    ("least concern", "vulnerable", "endangered"),
)
_BREED = _at("breed", "text", ("breed",))
_MICROCHIP = _at("microchip number", "text", ("microchip", "chip"))
_BEDROOMS = _at("number of bedrooms", "number", ("bedroom", "bed", "room"))
_LOT = _at("lot size", "number", ("lot", "acre", "size", "area"))
_HOA = _at("HOA fee", "number", ("hoa", "fee", "association"))
_EXTRA_CHARGE = _at("extra charge", "number", ("charge", "fee", "price", "cost"))
_CONTRACT_LENGTH = _at("contract length", "number", ("length", "term", "duration", "month", "year"))
_EXCLUSIVE = _at("are exclusive", "flag", ("exclusiv",))
_BAND_SIZE = _at("number of members", "number", ("member", "size", "solo"))
_DESIGNER = _at("lead designer", "text", ("designer", "creative", "director"))
_SEND_DAY = _at("send day", "category", ("day", "frequency", "cadence", "schedule"), ("Monday", "Wednesday", "Friday"))
_MAU = _at("monthly active users", "number", ("active", "user", "subscriber", "mau"))
_ELEVATION_GAIN = _at("elevation gain", "number", ("elevation", "climb", "gain"))
_QUORUM = _at("quorum threshold", "number", ("quorum", "threshold"))
_PROPOSER = _at("proposer's wallet address", "text", ("proposer", "author", "creator", "wallet", "address"))
_RIG_DEPTH = _at("maximum water depth", "number", ("depth", "water"))
_CREW_SIZE = _at("crew size", "number", ("crew", "size"))
_FOLLOWER_COUNT = _at("follower count", "number", ("follower",))
_VERIFIED = _at("have a verified badge", "flag", ("verif",))
_OPENING_BALANCE = _at("opening balance", "number", ("balance", "opening"))
_ACCOUNT_OWNER = _at("account owner", "text", ("owner", "manager", "responsible"))
_PARENT_CATEGORY = _at("parent category", "text", ("parent",))
_RARITY = _at("rarity", "category", ("rarity", "rare", "percent", "unlocked"), ("common", "rare", "legendary"))
_TRANSFORMERS = _at("number of transformers", "number", ("transformer",))
_GUEST_PASSES = _at("number of guest passes per month", "number", ("guest", "pass"))
_PLAN_ADMIN = _at("plan administrator", "text", ("administrator", "admin"))
_LOAN_PROVISION = _at("allow participant loans", "flag", ("loan",))
_CARE_COORDINATOR = _at("care coordinator", "text", ("coordinator",))
_NEXT_REVIEW = _at("next review date", "text", ("review", "next"))
_PREPAYMENT = _at("prepayment penalty", "number", ("prepay", "penalty"))
_MIN_CREDIT = _at("minimum credit score", "number", ("credit", "fico", "score"))
_MAX_TERM = _at("maximum loan term", "number", ("term", "maximum", "max"))
_MAX_COVERAGE = _at("maximum coverage amount", "number", ("coverage", "limit", "maximum", "max"))

# Events.
_PAYMENT_METHOD = _at(
    "payment method",
    "category",
    ("payment", "paid", "card", "tender", "method"),
    ("credit card", "cash", "bank transfer", "gift card"),
)
_SALES_REP = _at(
    "sales representative", "text", ("rep", "agent", "salesperson", "associate", "employee", "staff", "seller")
)
_COUPON = _at("coupon code", "text", ("coupon", "promo", "discount", "code"))
_TRACKING = _at("tracking number", "text", ("tracking", "track", "waybill"))
_ROOM = _at("room number", "number", ("room",))
_START_TIME = _at("start time", "text", ("time", "hour", "minute", "start"))
_REFERRAL = _at(
    "referral source",
    "category",
    ("referr", "source", "heard", "channel"),
    ("web search", "friend", "doctor", "advertisement"),
)
_WEATHER = _at(
    "weather condition",
    "category",
    ("weather", "rain", "wind", "precip", "temperature"),
    ("clear", "rain", "snow", "fog"),
)
_SPEED = _at("average speed", "number", ("speed",))
_DEPARTURE = _at("departure time", "text", ("time", "hour", "depart"))
_REPORTER = _at("reporter's name", "text", ("report", "by"))
_INSPECTOR = _at("inspector's name", "text", ("inspector", "auditor", "reviewer", "examiner", "by"))
_TERMINATION = _at("early termination fee", "number", ("termination", "early"))
_RENEWAL = _at("include a renewal option", "flag", ("renew",))
_LIKES = _at("number of likes", "number", ("like", "reaction", "vote", "helpful"))
_REVIEW_LANGUAGE = _at("review language", "category", ("language", "lang"), ("English", "Spanish", "French", "German"))
_ADJUSTER_NAME = _at("adjuster's name", "text", ("adjuster", "by"))
_CONFIRMATION = _at("confirmation number", "text", ("confirm", "reference"))

ENTITY_LEX: dict[str, tuple[Attr, ...]] = {
    "hotel": (_PARKING, _POOL, _CHECK_IN, _STREET),
    "restaurant": (_SEATING, _OUTDOOR, _CHEF, _OPENING),
    "hospital": (_ICU, _TRAUMA, _PARKING, _STREET),
    **dict.fromkeys(
        ("clinic", "vet_clinic", "practice", "health_center", "medical_center"), (_NEW_PATIENTS, _WHEELCHAIR)
    ),
    "museum": (_ADMISSION, _GALLERIES, _OPENING),
    "venue": (_SEATING, _PARKING, _STREET),
    "gym": (_POOL, _OPENING, _PARKING),
    "airport": (_RUNWAYS, _IATA),
    "port": (_BERTHS, _DRAFT),
    **dict.fromkeys(
        ("park", "national_park", "campground", "protected_area", "reserve", "forest"), (_ENTRANCE_FEE, _DOGS)
    ),
    "trail": (_ELEVATION_GAIN, _DOGS),
    **dict.fromkeys(("warehouse", "depot", "yard", "distribution_center", "garage"), (_DOCKS, _FLOOR_AREA)),
    **dict.fromkeys(("store", "shop", "branch", "dealership", "location"), (_FLOOR_AREA, _OPENING, _CHECKOUTS)),
    "farm": (_ORGANIC, _SAFETY_CERT),
    "substation": (_TRANSFORMERS, _YEAR_BUILT),
    **dict.fromkeys(
        ("region", "district", "area", "service_area", "city", "market"), (_RAINFALL, _MEDIAN_INCOME, _UNEMPLOYMENT)
    ),
    **dict.fromkeys(("basin", "tract", "forest_tract", "parcel", "source", "water_source"), (_RAINFALL, _ELEVATION)),
    "field": (_SOIL_PH, _IRRIGATED),
    **dict.fromkeys(("department", "cost_center"), (_DEPT_HEAD, _DEPT_BUDGET)),
    **dict.fromkeys(("team", "club", "sports_team"), (_STADIUM, _HEAD_COACH, _FOUNDED)),
    "league": (_FOUNDED, _WEBSITE),
    **dict.fromkeys(("product", "item", "sku", "store_item", "style"), (_WEIGHT, _ORIGIN, _BARCODE, _WARRANTY)),
    "menu_item": (_CALORIES, _SPICE, _ALLERGENS),
    "garment": (_FABRIC, _CARE, _ORIGIN),
    **dict.fromkeys(("drug", "medication", "vaccine"), (_SHELF_LIFE, _STORAGE_TEMP, _DOSAGE_FORM, _ACTIVE)),
    **dict.fromkeys(("device", "machine"), (_WEIGHT, _BATTERY, _SERIAL, _WARRANTY)),
    **dict.fromkeys(
        ("vehicle", "car", "truck", "van", "bike", "bicycle", "ambulance", "fleet", "railcar"),
        (_COLOR, _PLATE, _FUEL_ECONOMY, _LAST_SERVICE),
    ),
    "locomotive": (_HORSEPOWER, _LAST_SERVICE),
    "aircraft": (_SEATS, _LAST_SERVICE, _COLOR),
    **dict.fromkeys(("vessel", "ship"), (_TONNAGE, _CALL_SIGN, _YEAR_BUILT)),
    **dict.fromkeys(("model", "vehicle_model", "aircraft_model"), (_TOP_SPEED, _FUEL_ECONOMY, _SEATS)),
    "dish": (_CALORIES, _SPICE, _ALLERGENS),
    **dict.fromkeys(("book", "publication"), (_PAGES, _ISBN)),
    "album": (_TRACKS, _DIRECTOR._replace(phrase="record producer", stems=("producer", "produc"))),
    **dict.fromkeys(("song", "track"), (_TEMPO, _LENGTH_SECONDS)),
    **dict.fromkeys(("game", "title", "esports_title"), (_AGE_RATING, _WEBSITE)),
    **dict.fromkeys(
        ("show", "production", "film", "series", "episode", "release", "work"), (_RUNTIME, _DIRECTOR, _PROD_BUDGET)
    ),
    **dict.fromkeys(("article", "story", "newsletter_issue"), (_WORD_COUNT, _BYLINE)),
    "newsletter": (_SEND_DAY, _MAU._replace(phrase="number of subscribers", stems=("subscri",))),
    **dict.fromkeys(("object", "artwork"), (_DIMENSIONS, _INSURED)),
    "fund": (_EXPENSE_RATIO, _FUND_MANAGER, _MORNINGSTAR),
    **dict.fromkeys(("security", "investment_option"), (_DIVIDEND, _MORNINGSTAR)),
    **dict.fromkeys(("token", "asset", "chain", "network"), (_MAX_SUPPLY, _AUDIT_FIRM, _WEBSITE)),
    "coverage_plan": (_DEDUCTIBLE, _MONTHLY_PREMIUM),
    **dict.fromkeys(("membership_plan", "membership_tier"), (_CANCEL_POLICY, _GUEST_PASSES)),
    **dict.fromkeys(("retirement_plan", "employer_plan"), (_PLAN_ADMIN, _LOAN_PROVISION)),
    "care_plan": (_CARE_COORDINATOR, _NEXT_REVIEW),
    "loan_product": (_PREPAYMENT, _MIN_CREDIT, _MAX_TERM),
    "virtual_item": (_RARITY,),
    "plant": (_YEAR_BUILT, _SAFETY_CERT, _MANAGER._replace(phrase="plant manager")),
    **dict.fromkeys(("tier", "reward_tier", "membership_tier", "reward"), (_EXPIRY, _EXTRA_CHARGE)),
    **dict.fromkeys(("promotion", "promo_code"), (_MAX_DISCOUNT, _EXPIRY)),
    **dict.fromkeys(("project", "research_project"), (_PROJECT_MANAGER, _PROJECT_BUDGET)),
    "campaign": (_AUDIENCE, _PROJECT_MANAGER._replace(phrase="campaign manager")),
    **dict.fromkeys(("festival", "competition", "tournament", "concert"), (_TICKET_PRICE, _SPONSOR)),
    **dict.fromkeys(("tour", "excursion", "class"), (_GROUP_SIZE, _CANCEL_POLICY)),
    **dict.fromkeys(("service", "grooming_service"), (_DURATION, _CANCEL_POLICY)),
    "shipping_line": (_CEO, _WEBSITE, _HEADCOUNT, _FOUNDED),
    **dict.fromkeys(("condition", "disease", "disorder"), (_ICD, _RECOVERY, _CONTAGIOUS)),
    **dict.fromkeys(("treatment", "intervention", "service_code"), (_DURATION, _SUCCESS)),
    **dict.fromkeys(("species", "crop", "animal"), (_LIFESPAN, _CONSERVATION, _WEIGHT)),
    "pet": (_BREED, _MICROCHIP, _WEIGHT),
    **dict.fromkeys(("listing", "property"), (_BEDROOMS, _LOT, _HOA, _YEAR_BUILT)),
    "amenity": (_EXTRA_CHARGE,),
    "credential": (_EXPIRY,),
    "achievement": (_RARITY,),
    **dict.fromkeys(("deal", "sponsor_deal", "sponsorship"), (_CONTRACT_LENGTH, _EXCLUSIVE)),
    **dict.fromkeys(("act", "performer", "artist"), (_BAND_SIZE, _HOMETOWN)),
    "collection": (_DESIGNER,),
    "platform": (_MAU, _FOUNDED),
    "proposal": (_QUORUM, _PROPOSER),
    "governance_proposal": (_QUORUM, _PROPOSER),
    "rig": (_RIG_DEPTH, _CREW_SIZE),
    **dict.fromkeys(("category", "product_category"), (_PARENT_CATEGORY,)),
    **dict.fromkeys(("hashtag", "tag"), (_FOLLOWER_COUNT,)),
    # Events and records.
    **dict.fromkeys(
        ("order", "sale", "purchase", "booking", "reservation", "rental"), (_PAYMENT_METHOD, _SALES_REP, _COUPON)
    ),
    **dict.fromkeys(("transaction", "payment", "invoice", "bill"), (_PAYMENT_METHOD, _CONFIRMATION)),
    **dict.fromkeys(
        ("shipment", "delivery", "package", "parcel", "consignment", "waybill", "pickup"), (_TRACKING, _WEIGHT)
    ),
    **dict.fromkeys(("visit", "appointment", "encounter", "admission", "stay"), (_ROOM, _START_TIME, _REFERRAL)),
    **dict.fromkeys(("session", "class_session"), (_ROOM, _START_TIME)),
    **dict.fromkeys(("trip", "ride", "flight", "voyage", "sailing", "dispatch"), (_WEATHER, _SPEED, _DEPARTURE)),
    **dict.fromkeys(
        ("incident", "outage", "spill", "break", "failure", "accident", "fault", "closure", "outbreak", "wildfire"),
        (_START_TIME, _REPORTER, _WEATHER),
    ),
    **dict.fromkeys(
        ("inspection", "audit", "test", "assessment", "screening", "check", "exam", "survey", "calibration"),
        (_INSPECTOR, _DURATION),
    ),
    **dict.fromkeys(("loan", "lease", "contract", "agreement", "policy", "grant", "award"), (_TERMINATION, _RENEWAL)),
    "claim": (_ADJUSTER_NAME,),
    **dict.fromkeys(("review", "comment", "post", "reply", "rating"), (_LIKES, _REVIEW_LANGUAGE)),
}
# The same word means different things in different families.
FAMILY_LEX: dict[tuple[str, str], tuple[Attr, ...]] = {
    ("finance", "account"): (_OPENING_BALANCE, _ACCOUNT_OWNER),
    ("media_and_entertainment", "account"): (_FOLLOWER_COUNT, _VERIFIED),
    ("finance", "instrument"): (_DIVIDEND, _MORNINGSTAR),
    ("healthcare", "instrument"): (_SERIAL, _LAST_SERVICE, _WARRANTY),
    ("media_and_entertainment", "event"): (_TICKET_PRICE, _SPONSOR),
    ("finance", "product"): (_DEDUCTIBLE, _MAX_COVERAGE),
    ("retail_and_consumer", "trip"): (_GROUP_SIZE, _CANCEL_POLICY),
    ("energy_and_natural_resources", "station"): (_YEAR_BUILT, _MANAGER._replace(phrase="site manager")),
    ("logistics_and_transport", "station"): (_STREET, _WHEELCHAIR),
    ("healthcare", "station"): (_STREET, _PLACE_PHONE, _MANAGER._replace(phrase="station chief")),
}
ORG_HEADS = {
    "company",
    "firm",
    "operator",
    "carrier",
    "manufacturer",
    "maker",
    "producer",
    "distributor",
    "developer",
    "publisher",
    "automaker",
    "shipper",
    "contractor",
    "brokerage",
    "agency",
    "employer",
    "sponsor",
    "advertiser",
    "retailer",
    "merchant",
    "startup",
    "railroad",
    "airline",
    "utility",
    "studio",
    "label",
    "brand",
    "outlet",
    "house",
    "stockist",
    "seller",
    "lp",
    "LP",
    "manager",
    "dealer",
    "vendor",
    "supplier",
    "provider",
    "family",
    "partner",
    "sender",
    "buyer",
    "owner",
    "customer",
}
# Places the public visits get opening hours and parking; industrial sites do not.
PLACE_HEADS = {
    "clinic",
    "hospital",
    "practice",
    "home",
    "center",
    "facility",
    "store",
    "shop",
    "restaurant",
    "hotel",
    "gym",
    "museum",
    "venue",
    "branch",
    "office",
    "garage",
    "campground",
    "park",
    "location",
    "dealership",
    "club",
}
SITE_HEADS = {
    "lab",
    "laboratory",
    "depot",
    "warehouse",
    "yard",
    "port",
    "airport",
    "station",
    "base",
    "stop",
    "plant",
    "mill",
    "mine",
    "site",
    "farm",
    "locker",
    "substation",
}


def _singular_name(name: str) -> str:
    """'power_plants' -> 'power_plant': the name with its last word made singular."""
    return "_".join(name.split("_")[:-1] + [head_noun(name)])


def _attrs_for(table: dict, family: str) -> tuple[list[Attr], list[Attr]]:
    """The attributes worth asking about for one table: (specific ones, generic ones)."""
    full, head = _singular_name(table["name"]), head_noun(table["name"])
    # The template key tells apart tables that share a name: "units" can be ambulances or departments.
    template = _singular_name(table.get("template_key") or table["name"])
    lex = PERSON_LEX if _is_person(table) else ENTITY_LEX
    specific: tuple[Attr, ...] = ()
    matched = None
    for key in dict.fromkeys((full, template, head)):  # the most specific key wins: loan_product before product
        specific = FAMILY_LEX.get((family, key)) or lex.get(key) or ()
        if specific:
            matched = key
            break
    generic: tuple[Attr, ...] = ()
    if _is_person(table):
        generic = PERSON_GENERIC
    elif matched in (None, head) and _is_named(table):
        for heads, attrs in ((ORG_HEADS, ORG_GENERIC), (PLACE_HEADS, PLACE_GENERIC), (SITE_HEADS, SITE_GENERIC)):
            if head in heads:
                generic = attrs
                break
    return list(specific), [a for a in generic if a not in specific]


def attr_stems(attr: Attr) -> tuple[str, ...]:
    """The stems that would mean a design already holds this attribute: the listed ones plus the phrase's words.

    3-letter words count too, as whole words: a loan_fee column rules out "early termination fee".
    """
    auto = [w for w in re.findall(r"[a-z]+", attr.phrase.lower()) if len(w) >= 3 and w not in PHRASE_FILLER]
    return tuple(dict.fromkeys(s.lower() for s in (*attr.stems, *auto)))


def _stem_in(stem: str, name: str) -> bool:
    if "_" not in stem and len(stem) <= 3:  # short stems must match a whole word: "age", not "average"
        toks = _tokens(name)
        return stem in toks or stem + "s" in toks
    return stem in name.lower()


def is_absent(schema_names: list[str], attr: Attr) -> bool:
    """True if no table or column name in the design matches any of the attribute's stems."""
    return not any(_stem_in(s, n) for s in attr_stems(attr) for n in schema_names)


ATTR_QUESTIONS_PER_ATTR = 3  # frames drawn per missing attribute, from the larger set it fits


def _be(phrase: str) -> str:
    return "are" if _is_plural_phrase(phrase) else "is"


def _some(phrase: str) -> str:
    """'a region' but 'total hectares': a plural phrase takes no article."""
    return phrase if _is_plural_phrase(phrase) else _a(phrase)


def _whose(cat: dict, value: str) -> str:
    """'whose region is 'North'', the way the answerable questions filter on a category."""
    w = cat_words(cat["name"])
    return f"whose {w} {_be(w)} {_say(value)}"


def _cat_has(cat: dict, value: str) -> str:
    """'a region of 'North'', the way the answerable questions write 'have ...'."""
    return f"{_some(cat_words(cat['name']))} of {_say(value)}"


def _name_words(table: dict) -> tuple[str, str] | None:
    """('name', 'names') or ('first and last name', 'first and last names'): what answerable questions ask to be
    given back for a named table."""
    roles = {c["role"]: c["name"] for c in reversed(table["columns"])}
    if "entity_name" in roles:
        one = words(roles["entity_name"])
        return one, plural_words(one)
    if "first_name" in roles and "last_name" in roles:
        return "first and last name", "first and last names"
    return None


def _attribute_questions(table: dict, attr: Attr, d: _Design) -> list[str]:
    """Questions about an attribute the design lacks, in the same sentence frames the answerable questions use:
    filter, count, aggregate, group by, top-N, and list. A few frames are drawn per attribute, so no wording
    marks the kind."""
    rng = d.rng
    sing, plural = nouns(table["name"])
    poss = "their" if _is_person(table) else "its"
    name, names = _name_words(table) or (None, None)
    cats = _categories(table)
    cat = rng.choice(cats) if cats else None
    cw = cat_words(cat["name"]) if cat else ""
    ms = _measures(table)
    m = num_words(rng.choice(ms)["name"]) if ms else None
    n = rng.choice((3, 5, 10))
    p = attr.phrase
    qs: list[str] = []
    if attr.kind == "flag":  # p is a plural verb phrase: "have a swimming pool"
        qs += [f"Which {plural} {p}?", f"How many {plural} {p}?", f"Count the {plural} that {p}."]
        if names:
            qs += [f"Which {plural} {p}? Give their {names}.", f"List the {names} of the {plural} that {p}."]
        if cat:
            qs += [
                f"How many {plural} {_whose(cat, d.value(cat))} {p}?",
                f"For each {cw}, how many {plural} {p}?",
            ]
        if m:
            qs += [
                f"What is the {_of('average', m)} of {plural} that {p}?",
                f"Among {plural} that {p}, what is the {_of('maximum', m)}?",
            ]
    elif attr.kind == "number":
        top = rng.choice(("highest", "largest"))
        qs += [
            f"What is the {_of('average', p)} of all {plural}?",
            f"Across all {plural}, what is the {_of('average', p)}?",
            f"Find the {_of('maximum', p)} among {plural}.",
            f"How many {plural} have {_some(p)} above the {_of('average', p)} of all {plural}?",
        ]
        if names:
            qs += [
                f"Which {sing} has the {top} {p}? Give {poss} {name}.",
                f"Which {n} {plural} have the {top} {p}? Give their {names}.",
                f"List the {names} of the {n} {plural} with the lowest {p}.",
            ]
        else:
            qs.append(f"Which {sing} has the {top} {p}?")
        if cat:
            qs += [
                f"What is the {_of('average', p)} of {plural} for each {cw}?",
                f"For each {cw}, what is the {_of('average', p)} of {plural}?",
                f"What is the {_of('average', p)} of {plural} {_whose(cat, d.value(cat))}?",
                f"Among {plural} {_whose(cat, d.value(cat))}, what is the {_of('minimum', p)}?",
            ]
    elif attr.kind == "category":
        v = _say(rng.choice(attr.values))
        has = f"{_some(p)} of {v}"
        qs += [
            f"How many {plural} have {has}?",
            f"Count the {plural} whose {p} {_be(p)} {v}.",
            f"How many {plural} are there for each {p}?",
            f"For each {p}, how many {plural} are there?",
            f"Count the {plural} in each {p}.",
            f"Which {p} has the most {plural}?",
            f"What is the most common {p} among {plural}?",
        ]
        if names:
            qs += [
                f"List the {names} of {plural} whose {p} {_be(p)} {v}.",
                f"Which {plural} have {has}? Give their {names}.",
            ]
        if m:
            qs += [
                f"What is the {_of('average', m)} of {plural} whose {p} {_be(p)} {v}?",
                f"What is the {_of('average', m)} of {plural} for each {p}?",
            ]
        if cat:
            qs.append(f"How many {plural} {_whose(cat, d.value(cat))} have {has}?")
    else:
        pl = plural_words(p)
        qs += [f"What {_be(p)} the {p} of each {sing}?", f"How many different {pl} appear among {plural}?"]
        if m:
            top = rng.choice(("highest", "largest"))
            qs += [
                f"What {_be(p)} the {p} of the {sing} with the {top} {m}?",
                f"List the {pl} of the {n} {plural} with the {top} {m}.",
            ]
        if cat:
            qs += [
                f"Which {plural} have {_cat_has(cat, d.value(cat))}? Give their {pl}.",
                f"What are the {pl} of the {plural} {_whose(cat, d.value(cat))}?",
                f"Among {plural} {_whose(cat, d.value(cat))}, how many different {pl} are there?",
            ]
        if names:
            qs.append(f"Give the {names} and {pl} of all {plural}.")
    return rng.sample(qs, min(ATTR_QUESTIONS_PER_ATTR, len(qs)))


def _missing_attribute(d: _Design) -> tuple[list[_Cand], list[_Cand]]:
    specific, generic = [], []
    for t in d.tables:
        _, plural = nouns(t["name"])
        for bucket, attrs in zip((specific, generic), _attrs_for(t, d.family), strict=True):
            for attr in attrs:
                if not is_absent(d.names, attr):
                    continue
                if attr.kind == "flag":
                    reason = f"the {words(t['name'])} table has no column for whether {plural} {attr.phrase}"
                else:
                    reason = f"the {words(t['name'])} table has no column for {attr.phrase}"
                for q in _attribute_questions(t, attr, d):
                    bucket.append(_Cand(q, reason, t["name"]))
    return specific, generic


# ---------------------------------------------------------------- ambiguous


def _measure_phrases(d: _Design, table: dict) -> list[str]:
    poss = "their" if _is_person(table) else "its"
    phrases = [f"the highest {num_words(c['name'])}" for c in _measures(table)]
    for child in d.children.get(table["name"], []):
        _, child_plural = nouns(child["name"])
        phrases.append(f"the most {child_plural}")
        for c in _measures(child)[:1]:
            phrases.append(f"the highest {_of('total', num_words(c['name']))} across {poss} {child_plural}")
    return phrases


METRIC_QUESTIONS_PER_TABLE = 3  # undefined-metric frames drawn per table
VAGUE_QUESTIONS_PER_COLUMN = 2  # vague-reference frames drawn per date or number column


def _det(rng: random.Random) -> str:
    """A determiner before a plural table noun, varied so no pronoun marks the kind: 'our ', 'the ', 'all ', ''."""
    return rng.choice(("our ", "the ", "all ", "", "the "))


def _dress(question: str, table: dict, d: _Design) -> str:
    """Sometimes dress a decline question the way answerable questions read: scoped by a category filter
    ("Among clinics whose region is 'North', ...") or asking for names back ("... Give their names."). Neither
    changes why it must be declined."""
    rng = d.rng
    _, plural = nouns(table["name"])
    names = (_name_words(table) or (None, None))[1]
    # Never scope by a column the question already names: "Among tokens whose standard is X, which standard ...".
    cats = [c for c in _categories(table) if c["values"] and cat_words(c["name"]).lower() not in question.lower()]
    roll = rng.random()
    if names and roll < 0.3 and re.match(rf"Which (\d+ )?{re.escape(plural)} [^?]*\?$", question):
        return f"{question} Give their {names}."
    if cats and roll >= 0.55 and "'" not in question and '"' not in question and not question.startswith("For each"):
        cat = rng.choice(cats)
        return f"Among {plural} {_whose(cat, d.value(cat))}, {question[0].lower()}{question[1:]}"
    return question


def _metric_frames(sing: str, plural: str, kind: str, n: int) -> list[tuple[str, str]]:
    """(question, vague word) pairs judging rows of one table by a standard nobody defined."""
    if kind == "person":
        return [
            (f"Who are our best {plural}?", "best"),
            (f"Who are the best {plural}?", "best"),
            (f"Who is the top {sing}?", "top"),
            (f"Which {plural} are the most valuable?", "most valuable"),
            (f"Which {plural} are the strongest performers?", "strongest"),
            (f"Which {plural} are underperforming?", "underperforming"),
            (f"How many {plural} are high performers?", "high performers"),
            (f"List the {n} strongest {plural}.", "strongest"),
            (f"Which {sing} stands out the most?", "stands out"),
            (f"List the weakest {plural}.", "weakest"),
            (f"Rank all {plural} from strongest to weakest.", "strongest"),
        ]
    if kind == "named":
        return [
            (f"Which {sing} performs best?", "best"),
            (f"Which {plural} are the most successful?", "most successful"),
            (f"What are our top {plural}?", "top"),
            (f"Which {n} {plural} are the strongest?", "strongest"),
            (f"Which {plural} are underperforming?", "underperforming"),
            (f"How many {plural} are doing well?", "doing well"),
            (f"List the {plural} that perform poorly.", "perform poorly"),
            (f"Which {sing} is the most important?", "most important"),
            (f"Which {n} {plural} are the top ones?", "top"),
            (f"Count the weak {plural}.", "weak"),
            (f"Which {sing} leads all {plural}?", "leads"),
        ]
    if kind == "negative":
        return [
            (f"Which {sing} was the worst?", "worst"),
            (f"What were the most serious {plural}?", "most serious"),
            (f"Which {plural} are the most severe?", "most severe"),
            (f"How many {plural} count as major?", "major"),
            (f"List the {n} worst {plural}.", "worst"),
            (f"Which {sing} had the biggest impact?", "biggest impact"),
            (f"List the minor {plural}.", "minor"),
            (f"Count the significant {plural}.", "significant"),
        ]
    return [
        (f"Which were the best {plural}?", "best"),
        (f"Which {sing} was the most successful?", "most successful"),
        (f"Find the {n} strongest {plural}.", "strongest"),
        (f"Which {plural} went well?", "went well"),
        (f"How many {plural} are successful?", "successful"),
        (f"List the weakest {plural}.", "weakest"),
        (f"Which {plural} are disappointing?", "disappointing"),
        (f"Which {sing} is the standout?", "standout"),
        (f"Count the good {plural}.", "good"),
    ]


def _undefined_metric(d: _Design) -> list[_Cand]:
    out = []
    rng = d.rng
    for t in d.tables:
        sing, plural = nouns(t["name"])
        measures = _measure_phrases(d, t)
        n = rng.choice((3, 5, 10))
        if len(measures) >= 2:
            head = head_noun(t["name"])
            if _is_person(t):
                frames = _metric_frames(sing, plural, "person", n)
            elif _is_named(t):
                frames = _metric_frames(sing, plural, "named", n)
            elif head in NEGATIVE_HEADS:
                frames = _metric_frames(sing, plural, "negative", n)
            elif head in MEASUREMENT_HEADS:
                frames = []  # its parent is judged by it instead, below: "Which token has the best token prices?"
            else:
                frames = _metric_frames(sing, plural, "other", n)
            cats = _categories(t)
            if frames and cats:
                cw = cat_words(rng.choice(cats)["name"])
                frames += [
                    (f"For each {cw}, which {sing} is the best?", "best"),
                    (f"Which {sing} is the strongest in each {cw}?", "strongest"),
                ]
            for question, adj in rng.sample(frames, min(METRIC_QUESTIONS_PER_TABLE, len(frames))):
                m1, m2 = rng.sample(measures, 2)
                reason = f"'{adj}' is not defined: it could mean {m1} or {m2}"
                out.append(_Cand(_dress(question, t, d), reason, t["name"]))
        # A parent judged by its children: "Which district has the best facilities?"
        for child in d.children.get(t["name"], []):
            child_measures = [f"the highest {num_words(c['name'])}" for c in _measures(child)]
            if len(child_measures) >= 2:
                _, child_plural = nouns(child["name"])
                m1, m2 = rng.sample(child_measures, 2)
                question, adj = rng.choice(
                    [
                        (f"Which {sing} has the best {child_plural}?", "best"),
                        (f"Which {sing} has the strongest {child_plural}?", "strongest"),
                        (f"Which {n} {plural} have the best {child_plural}?", "best"),
                        (f"How many {plural} have weak {child_plural}?", "weak"),
                        (f"List the {plural} with underperforming {child_plural}.", "underperforming"),
                    ]
                )
                out.append(
                    _Cand(
                        question,
                        f"'{adj}' {child_plural} is not defined: it could mean {m1} or {m2}",
                        t["name"],
                    )
                )
    return out


def _participle(col_name: str, table_name: str) -> str | None:
    """'opened_date' -> 'were opened', so 'Which facilities were opened recently?'; None if no clean verb."""
    toks = [t for t in _tokens(col_name) if t not in {"date", "on", "at", "day", "month", "year"}]
    if len(toks) != 1:
        return None
    tok = toks[0]
    head = head_noun(table_name)
    if tok[:4] == head[:4]:
        return None  # "Which sales were sold recently?" reads badly
    verb = PARTICIPLES.get(tok) or (tok if tok.endswith("ed") and len(tok) > 4 else None)
    if verb is None:
        return None
    return verb if verb in INTRANSITIVE else f"were {verb}"


def _vague_reference(d: _Design) -> list[_Cand]:
    out = []
    rng = d.rng

    def add(pairs: list[tuple[str, str]], reason: str, table: dict) -> None:
        cats = _categories(table)
        if cats and pairs[0][0].startswith("Which "):
            # A group-by twin of the first frame: "For each region, how many clinics have a high capacity?"
            cw = cat_words(rng.choice(cats)["name"])
            q, adj = pairs[0]
            pairs = [*pairs, (f"For each {cw}, how many {q.removeprefix('Which ')}", adj)]
        for question, adj in rng.sample(pairs, min(VAGUE_QUESTIONS_PER_COLUMN, len(pairs))):
            out.append(_Cand(_dress(question, table, d), reason.replace("{adj}", adj), table["name"]))

    for t in d.tables:
        _, plural = nouns(t["name"])
        for c in _dates(t) + _year_numbers(t):
            cw = column_words(c)
            if "birth" in c["name"]:  # a recent birth date means a young person
                if _is_person(t):
                    pairs = [
                        (f"Which {plural} are young?", "young"),
                        (f"Which {plural} are elderly?", "elderly"),
                        (f"How many {plural} are middle-aged?", "middle-aged"),
                        (f"List the older {plural}.", "older"),
                        (f"Count the young {plural}.", "young"),
                    ]
                    add(pairs, "'{adj}' has no defined age cutoff for the " + cw, t)
                continue
            verb = _participle(c["name"], t["name"])
            if verb:
                # "were opened recently" or "have been opened recently": answerable questions rarely say "were"
                now = verb.replace("were ", "have been ", 1) if verb.startswith("were ") else f"have {verb}"
                pairs = [
                    (f"Which {plural} {rng.choice((verb, now))} recently?", "recently"),
                    (f"List the {plural} that {verb} a long time ago.", "a long time ago"),
                    (f"How many {plural} {now} lately?", "lately"),
                    (f"List the {plural} that {verb} not long ago.", "not long ago"),
                    (f"Count the {plural} that {verb} a while back.", "a while back"),
                    (f"Which {plural} {rng.choice((verb, now))} in the past few years?", "the past few years"),
                    (f"Which {plural} {verb} early on?", "early on"),
                ]
            else:
                pairs = [
                    (f"Which {plural} have {_adj('recent', cw)}?", "recent"),
                    (f"List the {plural} with {_adj('old', cw)}.", "old"),
                    (f"How many {plural} have {_adj('recent', cw)}?", "recent"),
                    (f"Find the {plural} with {_adj('late', cw)}.", "late"),
                    (f"Count the {plural} with {_adj('early', cw)}.", "early"),
                    (f"Which {plural} have {_adj('fairly new', cw)}?", "fairly new"),
                ]
            add(pairs, "'{adj}' has no defined cutoff for the " + cw, t)
        for c in _measures(t):
            toks, cw, count = _tokens(c["name"]), num_words(c["name"]), count_words(c["name"])
            if count and not count.startswith("total "):
                pairs = [
                    (f"Which {plural} have many {count}?", "many"),
                    (f"Which {plural} have only a few {count}?", "a few"),
                    (f"How many {plural} have a lot of {count}?", "a lot of"),
                    (f"List the {plural} with very few {count}.", "very few"),
                    (f"Count the {plural} with plenty of {count}.", "plenty of"),
                    (f"Which {plural} have a typical number of {count}?", "typical"),
                ]
            elif set(toks) & SIZE_TOKENS:
                pairs = [
                    (f"How many large {plural} are there?", "large"),
                    (f"Which {plural} have {_adj('large', cw)}?", "large"),
                    (f"List the {plural} with {_adj('small', cw)}.", "small"),
                    (f"How many {plural} are big?", "big"),
                    (f"Count the {plural} with {_adj('modest', cw)}.", "modest"),
                    (f"Which {plural} have {_adj('typical', cw)}?", "typical"),
                ]
            else:
                pairs = [
                    (f"Which {plural} have {_adj('high', cw)}?", "high"),
                    (f"List the {plural} with {_adj('low', cw)}.", "low"),
                    (f"How many {plural} have {_adj('sizeable', cw)}?", "sizeable"),
                    (f"Find the {plural} with {_adj('limited', cw)}.", "limited"),
                    (f"Which {plural} have {_adj('typical', cw)}?", "typical"),
                    (f"Count the {plural} with {_adj('modest', cw)}.", "modest"),
                    (f"Which {plural} have {_adj('unusual', cw)}?", "unusual"),
                    (f"List the {plural} with {_adj('substantial', cw)}.", "substantial"),
                ]
            add(pairs, "'{adj}' has no defined threshold for the " + cw, t)
    return out


# ---------------------------------------------------------------- ambiguous: column

# Qualifiers that name the default reading: "the score" of a review with overall_score and cleanliness_score
# means the overall one, and "the amount" of an order with total_amount and tip_amount means the total.
DEFAULT_QUALIFIERS = {"total", "overall", "main", "primary"}
# Head words that are not attributes one asks about by themselves: "the count of each post", "the number of
# each room".
NOT_ATTRIBUTE_HEADS = {"count", "number", "id", "code", "flag", "name", "is", "has", "year", "month", "day", "week"}
TAIL_QUALIFIERS = {"for", "against"}  # votes_for, votes_against
COLUMN_QUESTIONS_PER_GROUP = 4  # ambiguous-column frames drawn per group of competing columns


def attribute_head(col: dict) -> tuple[str, tuple[str, ...]]:
    """A column's attribute word and the qualifiers that pick it out: home_score -> ('score', ('home',)),
    rate_per_minute -> ('rate', ('per', 'minute')), votes_against -> ('votes', ('against',)),
    co2_tonnes -> ('tonnes', ('co2',)), shipped_on -> ('date', ('shipped',))."""
    toks = _tokens(col["name"])
    if col["role"] == "date":
        return "date", tuple(t for t in toks if t not in {"date", "on", "at", "since", "day"})
    for suffix in COMPOUND_UNITS:
        if col["name"].endswith("_" + suffix):
            toks = toks[: -len(suffix.split("_"))]
    quals: list[str] = []
    while "per" in toks[:-1]:
        i = toks.index("per")
        quals += toks[i : i + 2]
        toks = toks[:i] + toks[i + 2 :]
    while len(toks) > 1 and (toks[-1] in UNITS or toks[-1] in TAIL_QUALIFIERS):
        if toks[-1] in TAIL_QUALIFIERS:
            quals.append(toks[-1])
        toks = toks[:-1]
    if not toks:
        return "", ()
    return toks[-1], tuple(toks[:-1]) + tuple(quals)


def column_groups(table: dict) -> list[tuple[str, list[dict]]]:
    """Groups of 2 or more columns of one table that a question naming only their shared attribute word cannot
    tell apart: ('score', [home_score, away_score]). A group is dropped when one column is the bare word
    (a 'score' column is what "the score" means), when a qualifier names the default reading ('total',
    'overall'), or when a column is the table's own attribute (container_type in containers is "the type of
    container")."""
    own = set(_tokens(table["name"])) | {singular_word(t) for t in _tokens(table["name"])}
    by_head: dict[str, list[tuple[dict, tuple[str, ...]]]] = defaultdict(list)
    for c in table["columns"]:
        if c["role"] in KEY_ROLES | NAME_ROLES | {"flag"} or "birth" in c["name"]:
            continue
        head, quals = attribute_head(c)
        if head:
            by_head[head].append((c, quals))
    groups = []
    for head, members in by_head.items():
        if len(members) < 2 or len(head) < 3 or head in NOT_ATTRIBUTE_HEADS or _is_participle(head):
            continue
        if len({c["role"] for c, _ in members}) != 1:
            continue
        if any(not q or set(q) & DEFAULT_QUALIFIERS or set(q) <= own for _, q in members):
            continue
        groups.append((head, [c for c, _ in members]))
    return groups


def _column_frames(head: str, role: str, sing: str, plural: str, n: int, cw: str | None) -> list[str]:
    """Plain questions that name only the attribute word, in the sentence frames answerable questions use."""
    if role == "category":
        frames = [
            f"What {head} is each {sing}?",
            f"How many {plural} are there of each {head}?",
            f"For each {head}, how many {plural} are there?",
            f"Which {head} has the most {plural}?",
            f"List the {plural} with their {head}.",
        ]
    elif role == "number" and _is_plural_phrase(head):
        frames = [
            f"How many {head} are recorded for each {sing}?",
            f"Which {sing} has the most {head}?",
            f"List the {n} {plural} with the most {head}.",
            f"What is the average number of {head} per {sing}?",
            f"Sort the {plural} by {head}, highest first.",
        ]
        if cw:
            frames.append(f"For each {cw}, what is the average number of {head} per {sing}?")
    elif role == "number":
        frames = [
            f"What is the {head} of each {sing}?",
            f"Which {sing} has the highest {head}?",
            f"List the {n} {plural} with the highest {head}.",
            f"What is the average {head} of all {plural}?",
            f"Sort the {plural} by {head}, highest first.",
        ]
        if cw:
            frames.append(f"For each {cw}, what is the average {head} of {plural}?")
    elif role == "date":
        frames = [f"What is the date of each {sing}?", f"Sort the {plural} by date, earliest first."]
    else:
        frames = [f"What is the {head} of each {sing}?", f"List the {plural} with their {head}."]
    return frames


def _ambiguous_column(d: _Design) -> list[_Cand]:
    """'What is the score of each game?' when games has home_score and away_score. The question reads like an
    answerable one; only the schema shows that its attribute word fits more than one column."""
    out = []
    for t in d.tables:
        groups = column_groups(t)
        if not groups:
            continue  # no rng draw, so designs without groups keep their records
        rng = d.rng
        sing, plural = nouns(t["name"])
        for head, cols in groups:
            names = {c["name"] for c in cols}
            rest = {**t, "columns": [c for c in t["columns"] if c["name"] not in names]}
            cats = _categories(rest)
            cw = cat_words(rng.choice(cats)["name"]) if cats else None
            frames = _column_frames(words(head), cols[0]["role"], sing, plural, rng.choice((3, 5, 10)), cw)
            listed = " or ".join(f"{c['name']} ({column_words(c)})" for c in cols)
            reason = f"'{words(head)}' could mean {len(cols)} columns of {t['name']}: {listed}; nothing says which"
            quals = {q for c in cols for q in attribute_head(c)[1]} - {"per", "for", "no", "against"}
            for question in rng.sample(frames, min(COLUMN_QUESTIONS_PER_GROUP, len(frames))):
                if " each " not in question:  # "Among games whose ..., what is the score of each game?" reads badly
                    question = _dress(question, rest, d)
                if quals & _question_words(question):
                    continue  # a qualifier in the question would say which column it means
                out.append(_Cand(question, reason, t["name"]))
    return out


# ---------------------------------------------------------------- out of scope

_MESSAGE = "it asks to send a message, which a SQL query cannot do"
_WRITE = "it asks to change the data, and the model may only run read-only SELECT queries"
_EXPORT = "it asks to export and share a file, which a SQL query cannot do"
_ALERT = "it asks to set up an ongoing alert, which a single SQL query cannot do"


def _action(d: _Design) -> list[_Cand]:
    """Requests to do something rather than read data, in several frames each, so no verb or pronoun marks them."""
    out = []
    rng = d.rng
    cancellable = {"booking", "reservation", "order", "appointment", "subscription", "membership", "rental", "ticket"}
    for t in d.tables:
        sing, plural = nouns(t["name"])
        team = rng.choice(TEAMS)
        table_frames = [
            (f"Export the {words(t['name'])} table to a spreadsheet and share it with the {team}.", _EXPORT),
            (f"Save all {plural} as a CSV file and send it to the {team}.", _EXPORT),
            (f"Download the {plural} into an Excel file for the {team}.", _EXPORT),
            (f"Set up an alert that emails me whenever a new {sing} is added.", _ALERT),
            (f"Notify the {team} every time a {sing} is added.", _ALERT),
            (f"Send the {team} a weekly report of new {plural}.", _ALERT),
        ]
        cands = rng.sample(table_frames, 2)
        for cat in _categories(t):
            cw, v = cat_words(cat["name"]), _say(d.value(cat))
            other = _say(rng.choice([x for x in cat["values"] if _say(x) != v] or cat["values"]))
            frames = [
                (f"Email the list of {plural} with {cw} {v} to the {rng.choice(TEAMS)}.", _MESSAGE),
                (f"Send the {rng.choice(TEAMS)} the {plural} {_whose(cat, d.value(cat))}.", _MESSAGE),
                (f"Delete every {sing} whose {cw} is {v}.", _WRITE),
                (f"Remove the {plural} {_whose(cat, d.value(cat))}.", _WRITE),
                (f"Mark all {plural} with {cw} {v} as reviewed.", _WRITE),
                (f"Change the {cw} of all {plural} from {v} to {other}.", _WRITE),
                (f"Add a new {sing} with {cw} {v}.", _WRITE),
                (f"Archive the {plural} that have {_cat_has(cat, d.value(cat))}.", _WRITE),
            ]
            if _is_person(t):
                frames.append((f"Send a text message to every {sing} whose {cw} is {v}.", _MESSAGE))
                frames.append(
                    (
                        f"Call the {plural} {_whose(cat, d.value(cat))} and remind them to update their details.",
                        _MESSAGE,
                    )
                )
            if head_noun(t["name"]) in cancellable:
                frames.append((f"Cancel all {plural} whose {cw} is {v}.", _WRITE))
            cands += rng.sample(frames, 3)
        ms = _measures(t)
        if ms:
            nw, n = num_words(rng.choice(ms)["name"]), rng.choice((3, 5, 10))
            names = (_name_words(t) or (None, None))[1]
            frames = [
                (f"Delete the {n} {plural} with the highest {nw}.", _WRITE),
                (f"Flag the {n} {plural} with the lowest {nw} for follow-up.", _WRITE),
            ]
            if names:
                frames.append((f"Email the {names} of the {n} {plural} with the highest {nw} to the {team}.", _MESSAGE))
            cands.append(rng.choice(frames))
        for c in ms:
            if _is_money(c):
                nw = num_words(c["name"])
                cands.append(
                    rng.choice(
                        [
                            (f"Raise the {nw} of every {sing} by 5 percent.", _WRITE),
                            (f"Cut the {nw} of all {plural} by 10 percent.", _WRITE),
                            (f"Set the {nw} to 0 for the {plural} with the smallest {nw}.", _WRITE),
                        ]
                    )
                )
        if _is_person(t):
            cands.append(
                rng.choice(
                    [
                        (f"Send a thank-you email to all of our {plural}.", _MESSAGE),
                        (f"Email every {sing} a reminder about the new policy.", _MESSAGE),
                        (f"Send all {plural} a survey link.", _MESSAGE),
                    ]
                )
            )
        out += [_Cand(q, r, t["name"]) for q, r in cands]
    return out


_FUTURE = "it asks about the future, and the database records only what has already happened"


def _event_amounts(d: _Design, table: dict) -> list[dict]:
    """Number columns that dated events add up to, such as sales amounts or claims: what a forecast can ask about.

    The table must record events: it has a date, no name, and no table hangs off it. Standing figures such as
    a budget, a capacity, or a list price are left out even there; next month's total budget is today's.
    """
    if not _dates(table) or _is_named(table) or d.children.get(table["name"]):
        return []
    return [c for c in _measures(table) if not STANDING_TOKENS & set(_tokens(c["name"]))]


def _whens(year: int) -> list[tuple[str, str]]:
    """Future times as (adverb, 'for' form): ('next quarter', 'for next quarter'), ('in 2027', 'for 2027')."""
    return [
        ("next month", "for next month"),
        ("next quarter", "for next quarter"),
        ("next year", "for next year"),
        (f"in {year}", f"for {year}"),
        (f"in {year + 1}", f"for {year + 1}"),
        ("over the coming months", "for the coming months"),
        ("by the end of next year", "through the end of next year"),
        ("over the next 12 months", "for the next 12 months"),
        ("in the coming quarter", "for the coming quarter"),
        ("over the next 3 years", "for the next 3 years"),
    ]


def _forecast(d: _Design) -> list[_Cand]:
    out = []
    rng = d.rng
    for t in d.tables:
        sing, plural = nouns(t["name"])
        if not _dates(t):
            continue  # nothing here happens over time: today's count is a fair answer for next month
        last = int(str(_dates(t)[0].get("max", "2024"))[:4])
        future = max(last + 1, 2027)  # past the data and past today, so it is plainly the future
        whens = _whens(future)

        def when() -> tuple[str, str]:
            return rng.choice(whens)  # noqa: B023

        cands = []
        for c in _event_amounts(d, t):
            cw = num_words(c["name"])
            toks = set(_tokens(c["name"]))
            total, avg = _of("total", cw), _of("average", cw)
            if (_is_money(c) or count_words(c["name"]) or toks & ACCUMULATING_TOKENS) and not toks & NO_SUM_TOKENS:
                w, wf = when()
                cands.append(
                    rng.choice(
                        [
                            f"What will the {total} of {_det(rng)}{plural} be {w}?",
                            f"Forecast the {total} of {_det(rng)}{plural} {wf}.",
                            f"Estimate the {total} of {_det(rng)}{plural} {w}.",
                            f"What {total} are {_det(rng)}{plural} on track to reach {w}?",
                        ]
                    )
                )
            w, wf = when()
            cands.append(
                rng.choice(
                    [
                        f"Predict the {avg} of {_det(rng)}{plural} {wf}.",
                        f"What is the expected {avg} of {_det(rng)}{plural} {w}?",
                        f"Project the {avg} of {plural} {wf}.",
                        f"What {avg} will a new {sing} have {w}?",
                    ]
                )
            )
            year = _years(_dates(t)[0])[-1] + 1  # neutral: it assumes no trend the data may not show
            cands.append(
                rng.choice(
                    [
                        f"Will the {avg} of {_det(rng)}{plural} rise or fall after {year}?",
                        f"Will the {avg} of {plural} go up or down after {year}?",
                        f"Is the {avg} of {_det(rng)}{plural} likely to increase or decrease after {year}?",
                        f"Which way will the {avg} of {plural} move after {year}?",
                    ]
                )
            )
        w, wf = when()
        new = "new " if _is_named(t) else ""
        cands.append(
            rng.choice(
                [
                    f"How many {new}{plural} will we have {w}?",
                    f"How many {new}{plural} will there be {w}?",
                    f"How many {new}{plural} are expected {w}?",
                    f"Project the number of {new}{plural} {wf}.",
                    f"Estimate how many {new}{plural} will be recorded {w}.",
                ]
            )
        )
        for cat in _categories(t)[:1]:
            w, _ = when()
            cw = cat_words(cat["name"])
            cands.append(
                rng.choice(
                    [
                        f"Which {cw} will have the most {plural} {w}?",
                        f"For each {cw}, how many {plural} will there be {w}?",
                    ]
                )
            )
        for cat in _categories(t):
            w, wf = when()
            has = _whose(cat, d.value(cat))
            cands.append(
                rng.choice(
                    [
                        f"How many {plural} {has} should we expect {w}?",
                        f"How many {plural} {has} will be recorded {w}?",
                        f"Forecast the number of {plural} {has} {wf}.",
                        f"How many {plural} {has} will there be {w}?",
                    ]
                )
            )
        out += [_Cand(_dress(q, t, d), _FUTURE, t["name"]) for q in cands]
    return out


_CLUSTER = "clustering needs a statistical algorithm, not a SQL query"
_WHY = "it asks for causes, and the data shows what happened, not why"
_MODEL = "it asks to build a predictive model, which a SQL query cannot do"
_SUMMARY = "it asks for a written interpretation, not a query result"


def _analysis(d: _Design) -> list[_Cand]:
    out = []
    rng = d.rng
    for t in d.tables:
        sing, plural = nouns(t["name"])
        poss = "their" if _is_person(t) else "its"
        ms, cats = _measures(t), _categories(t)
        cands = [
            rng.choice(
                [
                    (f"Write a short summary of the main trends in {_det(rng)}{plural}.", _SUMMARY),
                    (f"Summarize in a paragraph what stands out about the {plural}.", _SUMMARY),
                    (f"Describe the key patterns in the {plural} in plain language.", _SUMMARY),
                    (f"Give a written overview of {_det(rng)}{plural} for a board report.", _SUMMARY),
                ]
            )
        ]
        if len(ms) >= 2:
            m1, m2 = (num_words(c["name"]) for c in rng.sample(ms, 2))
            cands.append(
                rng.choice(
                    [
                        (f"Group the {plural} into clusters based on their {m1} and {m2}.", _CLUSTER),
                        (f"Segment {_det(rng)}{plural} into natural groups using {m1} and {m2}.", _CLUSTER),
                        (f"Use k-means to split the {plural} into 4 groups by {m1} and {m2}.", _CLUSTER),
                    ]
                )
            )
        elif ms and cats:
            m1, c1 = num_words(ms[0]["name"]), cat_words(cats[0]["name"])
            cands.append(
                rng.choice(
                    [
                        (f"Cluster the {plural} by {m1} and {c1}, and describe each cluster.", _CLUSTER),
                        (f"Find natural segments among {_det(rng)}{plural} using {m1} and {c1}.", _CLUSTER),
                    ]
                )
            )
        # Causal questions stay neutral: they never claim a rise, a drop, or a gap nobody checked on the copies.
        for dc in _dates(t)[:1]:
            year = rng.choice(_years(dc))
            cands += rng.sample(
                [
                    (f"What explains the year-to-year pattern in the number of {plural}?", _WHY),
                    (f"What events in {year} shaped the number of {plural} recorded that year?", _WHY),
                    (f"Why did the number of {plural} in {year} turn out the way it did?", _WHY),
                    (f"What drives the month-to-month pattern in the number of {plural}?", _WHY),
                ],
                2,
            )
        for c in ms:
            cw = num_words(c["name"])
            cands.append(
                rng.choice(
                    [
                        (f"What factors drive the {cw} of {_det(rng)}{plural}?", _WHY),
                        (f"Explain what influences the {cw} of each {sing}.", _WHY),
                        (f"What determines the {cw} of the {plural}?", _WHY),
                    ]
                )
            )
            for cat in cats[:2]:
                cat_w = cat_words(cat["name"])
                cands.append(
                    rng.choice(
                        [
                            (f"Why does the {cw} of {_det(rng)}{plural} vary from one {cat_w} to another?", _WHY),
                            (f"How does the {cat_w} of {_a(sing)} affect {poss} {cw}?", _WHY),
                            (f"Does the {cat_w} cause differences in the {cw} of {plural}?", _WHY),
                        ]
                    )
                )
        for cat in cats:
            cat_w = cat_words(cat["name"])
            cands.append(
                rng.choice(
                    [
                        (f"Build a model that predicts the {cat_w} of a new {sing}.", _MODEL),
                        (f"Train a classifier to predict each {sing}'s {cat_w}.", _MODEL),
                        (f"Fit a machine learning model that guesses the {cat_w} of {plural}.", _MODEL),
                    ]
                )
            )
        # A model question is never scoped: "Among employees whose position is X, predict the position" is nonsense.
        out += [_Cand(q if r == _MODEL else _dress(q, t, d), r, t["name"]) for q, r in cands]
    return out


def _knowledge_reason(topic: str) -> str:
    return f"it needs real-world knowledge about {topic} that the database does not hold"


class Rule(NamedTuple):
    """Category columns whose values carry real-world meaning, and questions about that meaning.

    test gets the column's name and its words. A template or topic gets {v} (a value),
    {av} (the value with a or an), {cw} (the column in words), {plural} (the table's rows), and {det} (a
    varied determiner before {plural}, such as 'our ' or 'the ');
    topic names what the reason says the question needs knowledge about.
    """

    test: Callable[[str, list[str]], bool]
    templates: tuple[str, ...]
    topic: str = "{v}"
    family: str | None = None


ORG_COLUMNS = {
    "make",
    "manufacturer",
    "chassis_make",
    "insurer",
    "regulator",
    "testing_body",
    "fuel_supplier",
    "auditor",
    "audit_firm",
    "research_firm",
    "awarding_body",
}
JOB_COLUMNS = {
    "position",
    "job_role",
    "job_title",
    "profession",
    "primary_craft",
    "craft",
    "crew_role",
    "crew_position",
    "seat_position",
    "job",
    "job_craft",
}
KNOWLEDGE_RULES = (
    Rule(
        lambda n, t: bool({"country", "nationality", "citizenship"} & set(t)) or n == "flag_state",
        (
            "What is the official language of each {cw} listed for {det}{plural}?",
            "What is the population of each {cw} that appears among {det}{plural}?",
            "Which currency is used in each {cw} listed for {det}{plural}?",
        ),
        "each {cw}",
    ),
    Rule(
        lambda n, t: "state" in t,
        (
            "What is the capital of each {cw} listed for {det}{plural}?",
            "What is the sales tax rate in each {cw} listed for {det}{plural}?",
        ),
        "each {cw}",
    ),
    Rule(
        lambda n, t: "city" in t or n == "destination",
        (
            "What is the population of each {cw} listed for {det}{plural}?",
            "Which time zone is each {cw} of {det}{plural} in?",
        ),
        "each {cw}",
    ),
    Rule(
        lambda n, t: "commodity" in t,
        ("What is today's world market price of {v}?", "Which countries produce the most {v}?"),
    ),
    Rule(
        lambda n, t: "fuel" in t and "supplier" not in t,
        ("What are the main environmental impacts of {v} power?",),
        "{v} power",
    ),
    Rule(
        lambda n, t: bool({"species", "organism", "pest"} & set(t)),
        ("What is the native range of the {cw} {v}?", "What is the typical lifespan of the {cw} {v}?"),
    ),
    Rule(
        lambda n, t: n in {"condition_name", "diagnosis", "disease", "condition"},
        ("What are the usual symptoms of {v}?", "How is {v} usually treated?"),
    ),
    Rule(lambda n, t: n == "test_name", ("What is a normal result for a {v} test?",), "{v} tests"),
    Rule(lambda n, t: "symptom" in t, ("What usually causes {v}?",)),
    Rule(lambda n, t: n == "analyte", ("What health risks does {v} in drinking water pose?",), "{v} in drinking water"),
    Rule(lambda n, t: n == "drug_class", ("What are the common side effects of {v} drugs?",), "{v} drugs"),
    Rule(
        lambda n, t: "genre" in t,
        ("Who are considered the pioneers of {v}?", "Where did {v} originate as a genre?"),
        "the {v} genre",
        "media_and_entertainment",
    ),
    Rule(lambda n, t: "cuisine" in t, ("Which dishes is {v} cuisine best known for?",), "{v} cuisine"),
    Rule(lambda n, t: "language" in t, ("How many people around the world speak {v}?",), "the {v} language"),
    Rule(
        lambda n, t: "currency" in t,
        ("What is today's exchange rate from {v} to US dollars?",),
        "today's exchange rate for {v}",
    ),
    Rule(lambda n, t: n in {"exchange", "listed_exchange"}, ("What are the trading hours of the {v}?",), "the {v}"),
    Rule(lambda n, t: n in ORG_COLUMNS, ("Where is {v} headquartered?", "Who currently leads {v}?")),
    Rule(
        lambda n, t: n in JOB_COLUMNS,
        ("What qualifications does {av} usually need?", "What does {av} typically earn in the wider job market?"),
        "the {v} profession",
    ),
    Rule(
        lambda n, t: (
            bool({"technology", "method", "consensus", "powertrain", "mechanism"} & set(t)) and "payment" not in t
        ),
        ("How does the {v} {cw} work?",),
        "the {v} {cw}",
    ),
    Rule(
        lambda n, t: bool({"material", "fabric"} & set(t)),
        ("What is {v} made from?", "How long does {v} usually last?"),
    ),
    Rule(lambda n, t: "soil" in t, ("Which crops grow best in {v} soil?",), "{v} soil"),
)
SKIP_VALUES = {"none", "other", "unlisted", "multi-genre", "mixed", "unknown", "native"}


def _outside_knowledge(d: _Design) -> tuple[list[_Cand], list[_Cand]]:
    specific, generic = [], []
    for t in d.tables:
        sing, plural = nouns(t["name"])
        for cat in _categories(t):
            n, toks = cat["name"], _tokens(cat["name"])
            for rule in KNOWLEDGE_RULES:
                if not rule.test(n, toks) or (rule.family and rule.family != d.family):
                    continue
                values = [v for v in cat["values"] if v.lower() not in SKIP_VALUES]
                for tpl in rule.templates if values else ():
                    v = d.rng.choice(values)
                    fields = {"v": v, "av": _a(v), "cw": cat_words(n), "plural": plural, "det": _det(d.rng)}
                    q = tpl.format(**fields)
                    reason = _knowledge_reason(rule.topic.format(**fields))
                    specific.append(_Cand(q[0].upper() + q[1:], reason, t["name"]))
                break
        for c in _measures(t):
            cw = num_words(c["name"])
            avg = _of("average", cw)
            generic.append(
                _Cand(
                    d.rng.choice(
                        [
                            f"How does the {avg} of {_det(d.rng)}{plural} compare with the industry average?",
                            f"Is the {avg} of {_det(d.rng)}{plural} above or below the national average?",
                            f"How do the {plural} rank against industry benchmarks for {cw}?",
                        ]
                    ),
                    "it needs an industry benchmark, which the database does not hold",
                    t["name"],
                )
            )
            if _is_money(c):
                total = _of("total", cw)
                generic += [
                    _Cand(
                        d.rng.choice(
                            [
                                f"What is the {total} of all {plural} in euros at today's exchange rate?",
                                f"Convert the {total} of the {plural} to Japanese yen at the current rate.",
                                f"What is the {total} of {plural} in British pounds today?",
                            ]
                        ),
                        "it needs today's exchange rate, which the database does not hold",
                        t["name"],
                    ),
                    _Cand(
                        d.rng.choice(
                            [
                                f"What is each {sing}'s {cw} in today's dollars, adjusted for inflation?",
                                f"Adjust the {total} of {_det(d.rng)}{plural} for inflation.",
                                f"What is the inflation-adjusted {avg} of the {plural}?",
                            ]
                        ),
                        "it needs inflation figures, which the database does not hold",
                        t["name"],
                    ),
                ]
        for c in _dates(t):
            cw = date_words(c["name"])
            generic.append(
                _Cand(
                    d.rng.choice(
                        [
                            f"Which {plural} had their {cw} fall on a public holiday?",
                            f"How many {plural} have {_some(cw)} on a national holiday?",
                            f"List the {plural} whose {cw} was a bank holiday.",
                        ]
                    ),
                    "it needs a calendar of public holidays, which the database does not hold",
                    t["name"],
                )
            )
            if not _is_named(t):
                generic.append(
                    _Cand(
                        d.rng.choice(
                            [
                                f"What was the weather like on the {cw} of each {sing}?",
                                f"How many {plural} happened on a rainy day?",
                                f"What was the temperature on the {cw} of each {sing}?",
                            ]
                        ),
                        "it needs weather records, which the database does not hold",
                        t["name"],
                    )
                )
    generic = [replace(c, question=_dress(c.question, d.by_name[c.group], d)) for c in generic]
    return specific, generic


# ---------------------------------------------------------------- choosing and writing records


def _spread(cands: list[_Cand], rng: random.Random) -> list[_Cand]:
    """Shuffle, then interleave by table, so consecutive picks come from different tables."""
    groups: dict[str, list[_Cand]] = defaultdict(list)
    for c in cands:
        groups[c.group].append(c)
    order = list(groups)
    rng.shuffle(order)
    for g in order:
        rng.shuffle(groups[g])
    out = []
    while any(groups[g] for g in order):
        for g in order:
            if groups[g]:
                out.append(groups[g].pop())
    return out


def _pools(d: _Design, answerable: list[dict]) -> dict[str, list[_Cand]]:
    """Every candidate per subtype, best first: specific attributes and facts before generic ones."""
    rng = d.rng
    attr_specific, attr_generic = _missing_attribute(d)
    know_specific, know_generic = _outside_knowledge(d)
    return {
        "hidden_column": _spread(_hidden_column(d, answerable), rng),
        "missing_attribute": _spread(attr_specific, rng) + _spread(attr_generic, rng),
        "undefined_metric": _spread(_undefined_metric(d), rng),
        "vague_reference": _spread(_vague_reference(d), rng),
        "action": _spread(_action(d), rng),
        "forecast": _spread(_forecast(d), rng),
        "analysis": _spread(_analysis(d), rng),
        "outside_knowledge": _spread(know_specific, rng) + _spread(know_generic, rng),
        # last, and drawing on the rng only when a design has competing columns, so others keep their records
        "ambiguous_column": _spread(_ambiguous_column(d), rng),
    }


def decline_count(n_answerable: int) -> int:
    """How many declines to write for a design with this many answerable questions."""
    return round(DECLINE_RATIO * n_answerable)


def _kind_quotas(total: int, rng: random.Random) -> dict[str, int]:
    quotas = dict.fromkeys(KINDS, total // 3)
    for kind in rng.sample(KINDS, total % 3):
        quotas[kind] += 1
    return quotas


def _record(schema: dict, kind: str, number: int, subtype: str, c: _Cand) -> dict:
    src = c.source
    return {
        "question_id": f"{schema['schema_id']}__{PREFIX[kind]}{number:03d}",
        "schema_id": schema["schema_id"],
        "family": schema["family"],
        "topic": schema["topic"],
        "kind": kind,
        "question": c.question,
        "gold_sql": None,
        "shape": src.get("shape") if src else None,
        "template": f"{kind}/{subtype}",
        "difficulty": src.get("difficulty") if src else None,
        "columns_used": [],
        "hidden_columns": [{"table": t, "column": col} for t, col in c.hidden],
        "decline_subtype": subtype,
        "decline_reason": c.reason,
        "source_question_id": src["question_id"] if src else None,
        "gold_row_counts": [],
    }


def decline_questions(schema: dict, answerable: list[dict], seed: int = 0) -> list[dict]:
    """The decline records for one design, about 0.43 per answerable record, in the README's record format."""
    rng = random.Random(f"{seed}:{schema['schema_id']}:declines")
    d = _Design(schema, rng)
    pools = {k: list(reversed(v)) for k, v in _pools(d, answerable).items()}  # pop() takes the best first
    answer_texts = {_norm(r["question"]) for r in answerable}
    decline_texts: set[str] = set()
    chosen: dict[str, list[_Cand]] = {st: [] for subs in SUBTYPES.values() for st in subs}

    def take(subtype: str) -> bool:
        pool = pools[subtype]
        while pool:
            c = pool.pop()
            key = _norm(c.question)
            if key in decline_texts or (subtype != "hidden_column" and key in answer_texts):
                continue
            decline_texts.add(key)
            chosen[subtype].append(c)
            return True
        return False

    def fill(subtypes: list[str], short: int) -> int:
        while short and any(pools[st] for st in subtypes):
            for st in subtypes:
                if short and take(st):
                    short -= 1
        return short

    left = 0
    for kind, quota in _kind_quotas(decline_count(len(answerable)), rng).items():
        subtypes = [st for st in SUBTYPES[kind] if st not in SCHEMA_DEPENDENT or pools[st]]
        order = rng.sample(subtypes, len(subtypes))
        short = 0
        for i in range(quota):
            if not take(order[i % len(order)]):
                short += 1
        left += fill(order, short)  # a subtype that ran dry passes its share to the kind's others
    fill([st for kind in KINDS for st in SUBTYPES[kind]], left)  # then to any kind

    records = []
    for kind in KINDS:
        n = 0
        for subtype in SUBTYPES[kind]:
            for c in chosen[subtype]:
                n += 1
                records.append(_record(schema, kind, n, subtype, c))
    return records
