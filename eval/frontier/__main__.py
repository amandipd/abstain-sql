"""Command line for the frontier runner. Run from the repo root:

    python -m eval.frontier presets
    python -m eval.frontier submit --model claude-opus-5-5 --subset dev200            # dry run: cost and preview
    python -m eval.frontier submit --model claude-opus-5-5 --subset dev200 --yes      # sends the batch
    python -m eval.frontier status --name claude-opus-5-5__dev200__normal
    python -m eval.frontier collect --name claude-opus-5-5__dev200__normal
    python -m eval.grade runs/frontier/claude-opus-5-5__dev200__normal.jsonl --c 1

--yes is the go-ahead: every API batch needs one, and a line in results/spend.md the day it runs. A 5-question
batch (`--split dev --n 5 --yes`) costs well under a cent and checks a new key and preset first.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from eval.frontier import common
from eval.generate import DATA_ROOT, load_records, load_schema, sample_questions

PROVIDERS = {
    "anthropic": "eval.frontier.anthropic_batch",
    "openai": "eval.frontier.openai_batch",
    "google": "eval.frontier.gemini_batch",
    "openrouter": "eval.frontier.openrouter_batch",
}
SUBSETS = {"dev200": Path("data/splits/dev200.json")}


def provider_module(name: str):
    return importlib.import_module(PROVIDERS[name])


def select_records(args) -> tuple[list[dict], str]:
    """The questions to send and the source name for the run's file name."""
    if args.subset:
        ids = json.loads((common.ROOT / SUBSETS[args.subset]).read_text(encoding="utf-8"))["question_ids"]
        by_id = {r["question_id"]: r for r in load_records("dev", None, DATA_ROOT)}
        missing = [q for q in ids if q not in by_id]
        if missing:
            raise SystemExit(f"{len(missing)} subset ids are not in the dev split, e.g. {missing[0]}")
        return [by_id[q] for q in ids], args.subset
    if args.questions:
        path = Path(args.questions)
        records = load_records(None, path, DATA_ROOT)
        source = path.stem
    else:
        records = load_records(args.split, None, DATA_ROOT)
        source = args.split
    if args.n:
        records = sample_questions(records, args.n, seed=0)
    return records, source


def cmd_presets(args) -> int:
    for name, p in sorted(common.PRESETS.items()):
        off = "off" if p.thinking_off else "ON (cannot be turned off)"
        print(
            f"{name}: {p.provider}, thinking {off}, batch ${p.batch_usd_per_m_input}/${p.batch_usd_per_m_output} "
            f"per million tokens in/out (read {p.prices_read}), settings {json.dumps(p.settings)}"
        )
        if p.note:
            print(f"    note: {p.note}")
    return 0


def cmd_submit(args) -> int:
    preset = common.preset_for(args.model)
    module = provider_module(preset.provider)
    records, source = select_records(args)
    schemas: dict[str, dict] = {}
    for r in records:
        if not r.get("schema_text"):  # an outside question carries its own layout
            load_schema(DATA_ROOT, r["schema_id"], schemas)
    items = common.build_items(records, schemas, variant=args.variant)
    max_tokens = args.max_tokens or preset.max_tokens
    requests = [module.build_request(it, preset, max_tokens) for it in items]
    name = common.run_name(preset.model, source, args.n if not args.subset else 0, args.variant)
    cost = common.estimate_cost(items, preset, preset.est_output_tokens)
    print(
        f"{name}: {cost['requests']} requests, about {cost['input_tokens']:,} input tokens; estimated "
        f"${cost['usd']:.2f} at batch prices with about {preset.est_output_tokens} output tokens per answer."
    )
    if not preset.thinking_off:
        print(f"Note: {preset.model} thinks on every request ({preset.note}); the estimate may run low.")
    if common.state_path(name).exists() and not args.force:
        raise SystemExit(f"{common.state_path(name)} exists: this batch was already sent. --force sends it again.")
    preview = common.OUT_DIR / f"{name}.preview.json"
    preview.parent.mkdir(parents=True, exist_ok=True)
    preview.write_text(json.dumps(requests[0], indent=2) + "\n", encoding="utf-8")
    if not args.yes:
        print(f"Dry run: nothing sent. First request written to {preview}. Add --yes to send the batch.")
        return 0
    client = module.make_client(common.require_key(module.KEY_ENV))
    batch_id = module.submit(client, requests)
    state = {
        "name": name,
        "provider": preset.provider,
        "preset": args.model,
        "model": preset.model,
        "settings": preset.settings,
        "thinking_off": preset.thinking_off,
        "variant": args.variant,
        "source": source,
        "max_tokens": max_tokens,
        "batch_id": batch_id,
        "estimate": cost,
        "question_ids": {it["custom_id"]: it["question_id"] for it in items},
    }
    print(f"Sent batch {batch_id}. Record: {common.write_state(name, state)}")
    print("Log it in results/spend.md today; check it with `status`, then `collect` when it has ended.")
    return 0


def _client_for(state: dict):
    module = provider_module(state["provider"])
    return module, module.make_client(common.require_key(module.KEY_ENV))


def cmd_status(args) -> int:
    state = common.read_state(args.name)
    module, client = _client_for(state)
    status = module.poll(client, state["batch_id"])
    print(f"{args.name}: {status['state']} ({status.get('provider_status')}), counts {status['counts']}")
    for error in status.get("errors", []):
        print(f"  batch error: {error}")
    return 0


def cmd_collect(args) -> int:
    state = common.read_state(args.name)
    module, client = _client_for(state)
    status = module.poll(client, state["batch_id"])
    if status["state"] != "ended":
        raise SystemExit(f"the batch has not ended yet: {status}")
    for error in status.get("errors", []):
        print(f"  batch error: {error}")
    preset = common.preset_for(state.get("preset", state["model"]))  # older records name only the model
    results = {r["custom_id"]: r for r in module.fetch(client, state["batch_id"])}
    if not results and status.get("errors"):
        raise SystemExit(f"the batch ended with no answers ({status.get('provider_status')}); nothing written")
    rows, missing = [], 0
    for cid, qid in state["question_ids"].items():
        result = results.get(cid)
        if result is None:
            missing += 1
            result = {"custom_id": cid, "error": "no result returned"}
        rows.append(common.to_row(result, qid, preset))
    out = common.OUT_DIR / f"{args.name}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    errors = sum(1 for r in rows if r["error"])
    tokens_in = sum(r["input_tokens"] or 0 for r in rows)
    tokens_out = sum(r["completion_tokens"] or 0 for r in rows)
    usd = tokens_in / 1e6 * preset.batch_usd_per_m_input + tokens_out / 1e6 * preset.batch_usd_per_m_output
    versions = sorted({r["model_version"] for r in rows if r["model_version"]})
    print(f"Wrote {len(rows)} rows to {out} ({errors} with errors, {missing} missing).")
    print(
        f"Model versions that answered: {versions}. Tokens: {tokens_in:,} in, {tokens_out:,} out; "
        f"about ${usd:.2f} at batch prices. Check the provider's bill and log it in results/spend.md."
    )
    billed = (status.get("usage") or {}).get("cost")
    if billed is not None:
        print(f"The provider billed ${billed:.4f} for this batch, before any top-up fee.")
    shown = out.relative_to(common.ROOT).as_posix() if out.is_relative_to(common.ROOT) else out
    print(f"Grade it: python -m eval.grade {shown} --c 1")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m eval.frontier", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("presets", help="list the frontier models and their settings").set_defaults(func=cmd_presets)

    s = sub.add_parser("submit", help="build the batch; send it only with --yes")
    s.add_argument("--model", required=True, help="a preset name; see `presets`")
    where = s.add_mutually_exclusive_group()
    where.add_argument("--split", default="test", help="a split name (default test)")
    where.add_argument("--subset", choices=sorted(SUBSETS), help="a fixed subset, such as dev200 for gate G6")
    where.add_argument("--questions", help="a .jsonl file of question records")
    s.add_argument("--n", type=int, default=0, help="a seeded sample of this many questions; 0 means all")
    s.add_argument("--variant", choices=common.VARIANTS, default="normal")
    s.add_argument("--max-tokens", type=int, default=0, help="the answer cap; 0 uses the preset's")
    s.add_argument("--yes", action="store_true", help="the go-ahead: actually send the batch")
    s.add_argument("--force", action="store_true", help="send again even though a record of this batch exists")
    s.set_defaults(func=cmd_submit)

    for cmd, func, text in (
        ("status", cmd_status, "how far a sent batch has got"),
        ("collect", cmd_collect, "download the answers as runs/frontier/<name>.jsonl"),
    ):
        p = sub.add_parser(cmd, help=text)
        p.add_argument("--name", required=True, help="the run name `submit` printed")
        p.set_defaults(func=func)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
