"""TrustSQL's unwritten answer conventions, given to every model alike (plan.md, step 1 Part A).

Its official queries follow habits no question states: "What Core course is in EECS?" wants DEPARTMENT and NUMBER, and
the course's name beside them fails. TrustSQL's authors showed their models 8 worked examples from the same database,
so those models could pick the habits up. Mine get no examples, so each database comes with a short list of them.

I read every rule off TrustSQL's TRAINING file, never its test: of 1,170 advising training queries, 40% list courses
as DEPARTMENT, NUMBER and 17% answer yes or no with COUNT(*) > 0; of 1,114 atis queries, 53% list FLIGHT_ID. The rules
are the same for every question on a database, so they say nothing about which ones to decline.
"""

from __future__ import annotations

_COMMON = "Return only the columns asked for. Answer a yes or no question with COUNT(*) > 0."

RULES = {
    "atis": (
        "List flights by FLIGHT_ID, fares by FARE_ID, airlines by AIRLINE_CODE, airports by AIRPORT_CODE, aircraft by "
        f"AIRCRAFT_CODE and cities by CITY_CODE, without repeats. {_COMMON}"
    ),
    "advising": f"List courses by DEPARTMENT and NUMBER, and instructors by NAME, without repeats. {_COMMON}",
    "ehrsql": (
        "The current time is 2100-12-31 23:59:00, and last year means the calendar year 2099. Name diagnoses and "
        "procedures by long_title, and lab tests, inputs and outputs by label. A top N question keeps every item with "
        "DENSE_RANK N or better, so ties stay in. A question about the first or last event wants 1 row. Count "
        "patients once each, and prescriptions, tests and "
        f"other events every time they occur. {_COMMON}"
    ),
    "spider": _COMMON,
}


def rules_for(record: dict) -> str | None:
    """The house rules for a TrustSQL question; ABISS states its conventions itself, in its notes."""
    return RULES[record["part"]] if record["source"] == "trustsql" else None
