"""Write the outside questions as self-contained files a model run can read (plan.md, step 1 Part A).

    python -m data.outside.prompts            # the early test and ABISS
    python -m data.outside.prompts --sealed   # the sealed Spider part: only at plan step 6

Each record gets its database's layout as `schema_text`, so eval/generate.py on a rented machine needs no database.
Every set is written twice. early_plain.jsonl has the bare layout, like my training prompts. early_helped.jsonl adds
sample values beside each column and the database's house rules (data/outside/house_rules.py); the pass mark reads this
one. A third file, early_helped_shuffled.jsonl, holds the same questions in another order, to check that no answer
depends on the questions before it (Part F). The official query is left out of all of them, so no answer key leaves
the laptop.
"""

from __future__ import annotations

import argparse
import random

from data.outside import common, house_rules

CHARS_PER_TOKEN = 3.0  # a cautious floor for Qwen on SQL text
PROMPT_TOKENS = 8_192 - 1_024  # eval/generate.py's --max-model-len less the answer cap


def self_contained(records: list[dict], layouts: dict[str, str], helped: bool) -> list[dict]:
    """The records with their layout added and the answer key removed; helped adds the house rules to the notes."""
    rows = []
    for r in records:
        row = {k: v for k, v in r.items() if k not in ("gold_sql", "eval_copies")}
        row["schema_text"] = layouts[r["schema_id"]]
        if helped and (rules := house_rules.rules_for(r)):
            row["notes"] = rules
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sealed", action="store_true", help="also write the final exam's questions (plan step 6 only)")
    args = ap.parse_args(argv)
    sources = {"early": common.EARLY, "abiss": common.ABISS_FILE}
    if args.sealed:
        sources["sealed_spider"] = common.SEALED
    for name, path in sources.items():
        records = common.read_jsonl(path)
        ids = sorted({r["schema_id"] for r in records})
        for helped in (False, True):
            layouts = {i: common.layout_path(i, helped).read_text(encoding="utf-8") for i in ids}
            rows = self_contained(records, layouts, helped)
            out = common.OUT / f"{name}_{'helped' if helped else 'plain'}.jsonl"
            common.write_jsonl(out, rows)
            longest = max(len(r["schema_text"]) + len(r["question"]) + len(r.get("notes") or "") for r in rows)
            fits = longest / CHARS_PER_TOKEN < PROMPT_TOKENS
            print(
                f"{out.name}: {len(rows):,} questions, longest {longest:,} characters{'' if fits else ' MAY NOT FIT'}"
            )
            if name == "early" and helped:
                random.Random(0).shuffle(rows)
                common.write_jsonl(common.OUT / "early_helped_shuffled.jsonl", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
