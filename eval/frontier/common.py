"""The provider-neutral half of the frontier runner: presets, requests, cost, keys, state, and output rows."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from data.generator import prompt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "frontier"
KEYS_FILE = ROOT / ".env.frontier"

# One step 10.4 run asks each model to check the question for flaws before answering (decision D11). This is a
# draft: step 10.5 settles the wording on the dev subset, then it is frozen like the rest of the prompt.
FLAW_CHECK_NOTE = (
    " Before answering, check whether the question can be answered from this schema exactly as asked; if it "
    "cannot, or if it has more than one reasonable reading, decline."
)
VARIANTS = ("normal", "check-flaws")


@dataclass(frozen=True)
class Preset:
    """One frontier model: which provider serves it, the settings sent with every request, and its batch prices.

    settings are provider-specific request fields (thinking, effort); a preset records them so every run of a
    model sends exactly the same thing. thinking_off is False when the model cannot turn its reasoning off.
    Prices are US dollars per million tokens at the batch rate (half the normal rate), read on `prices_read`.
    """

    provider: str
    model: str
    settings: dict = field(default_factory=dict)
    thinking_off: bool = True
    batch_usd_per_m_input: float = 0.0
    batch_usd_per_m_output: float = 0.0
    prices_read: str = ""
    note: str = ""
    # A model that always reasons counts its reasoning against the answer cap, so it gets more room than my models'
    # 1,024 tokens; est_output_tokens is the answer length behind its cost estimate.
    max_tokens: int = 1024
    est_output_tokens: int = 300


# Claude facts from Anthropic's API reference as bundled with Claude Code (cached 2026-11-03), checked 2026-12-14.
# Claude Opus 5.5 cannot turn thinking off: {"type": "disabled"} returns a 400 at every effort, so the lowest
# effort is the closest it gets, and its hidden thinking bills as output. Claude Sonnet 5.5 turns thinking off with
# {"type": "between_tools"}, allowed at effort "high" or below. On API version 2026-10-21 every Claude model
# rejects temperature, top_p and top_k with a 400, so no preset sends them.
PRESETS: dict[str, Preset] = {
    "claude-opus-5-5": Preset(
        provider="anthropic",
        model="claude-opus-5-5",
        settings={"output_config": {"effort": "low"}},
        thinking_off=False,
        batch_usd_per_m_input=2.0,
        batch_usd_per_m_output=10.0,
        prices_read="2026-12-14",
        note="thinking cannot be turned off; effort low is the minimum; thinking tokens bill as output",
        max_tokens=8192,
        est_output_tokens=800,
    ),
    "claude-sonnet-5-5": Preset(
        provider="anthropic",
        model="claude-sonnet-5-5",
        settings={"thinking": {"type": "between_tools"}, "output_config": {"effort": "low"}},
        batch_usd_per_m_input=1.0,
        batch_usd_per_m_output=5.0,
        prices_read="2026-12-14",
    ),
    # OpenAI facts from developers.openai.com (models, pricing, reasoning and batch guides), read 2026-12-14 by a
    # research agent; not yet checked against a live response. The Responses API's `reasoning.effort` sets the
    # thinking; "none" is accepted only by gpt-6.1-terra and gpt-6-luna, and the 2 larger models' lowest is "low".
    # temperature is accepted only at effort "none", so no preset sends it. The answer cap counts reasoning.
    "gpt-6.3-astra": Preset(
        provider="openai",
        model="gpt-6.3-astra",
        settings={"reasoning": {"effort": "low"}},
        thinking_off=False,
        batch_usd_per_m_input=4.0,
        batch_usd_per_m_output=20.0,
        prices_read="2026-12-14",
        note="OpenAI's flagship; reasoning cannot be turned off (lowest effort is low); reasoning bills as output",
        max_tokens=8192,
        est_output_tokens=800,
    ),
    "gpt-6.2-sol": Preset(
        provider="openai",
        model="gpt-6.2-sol",
        settings={"reasoning": {"effort": "low"}},
        thinking_off=False,
        batch_usd_per_m_input=1.0,
        batch_usd_per_m_output=5.0,
        prices_read="2026-12-14",
        note="reasoning cannot be turned off (lowest effort is low); reasoning bills as output",
        max_tokens=8192,
        est_output_tokens=800,
    ),
    "gpt-6.1-terra": Preset(
        provider="openai",
        model="gpt-6.1-terra",
        settings={"reasoning": {"effort": "none"}},
        batch_usd_per_m_input=0.5,
        batch_usd_per_m_output=2.5,
        prices_read="2026-12-14",
        note="OpenAI's mid tier; accepts effort none, so it runs with reasoning off",
    ),
    # Gemini facts from aistudio.google.com/docs (batch API, thinking, pricing), read 2026-12-14 by a research
    # agent; not yet checked against a live response. Gemini 3.1 Pro (still a preview) has no off switch for
    # thinking: thinking_level "low" is the lowest. Thinking bills as output.
    "gemini-3.1-pro-preview": Preset(
        provider="google",
        model="gemini-3.1-pro-preview",
        settings={"thinking_config": {"thinking_level": "low"}},
        thinking_off=False,
        batch_usd_per_m_input=1.0,
        batch_usd_per_m_output=6.0,
        prices_read="2026-12-14",
        note="thinking cannot be turned off (lowest thinking_level is low); thinking bills as output; preview model",
        max_tokens=8192,
        est_output_tokens=800,
    ),
    # The top model of each lab, read 2026-12-16 from each lab's listing through OpenRouter's public models API
    # (results/router_options.md). Direct ids: Anthropic's is confirmed; Google's Gemini 4 id is unverified until a
    # 5-question batch returns. Neither model can turn thinking off.
    "claude-fable-5-2": Preset(
        provider="anthropic",
        model="claude-fable-5-2",
        settings={"output_config": {"effort": "low"}},
        thinking_off=False,
        batch_usd_per_m_input=4.0,
        batch_usd_per_m_output=20.0,
        prices_read="2026-12-16",
        note="Anthropic's flagship; thinking cannot be turned off; effort low is the minimum; thinking bills as output",
        max_tokens=8192,
        est_output_tokens=800,
    ),
    "gemini-4-carbon": Preset(
        provider="google",
        model="gemini-4-carbon",
        settings={"thinking_config": {"thinking_level": "low"}},
        thinking_off=False,
        batch_usd_per_m_input=2.0,
        batch_usd_per_m_output=10.0,
        prices_read="2026-12-16",
        note="Google's top Gemini 4 model; id unverified; thinking cannot be turned off; thinking bills as output",
        max_tokens=8192,
        est_output_tokens=800,
    ),
    # The same 3 top models through OpenRouter: one key and one balance for all 3 labs, at each lab's price plus a
    # 5.5% fee on card top-ups. `provider` pins each request to the lab itself with no fallback, so a cloud reseller
    # never answers in its place. Prices are OpenRouter's batch prices, half its normal ones.
    "or-claude-fable-5.2": Preset(
        provider="openrouter",
        model="anthropic/claude-fable-5.2",
        settings={"reasoning": {"effort": "low"}, "provider": {"only": ["anthropic"], "allow_fallbacks": False}},
        thinking_off=False,
        batch_usd_per_m_input=4.0,
        batch_usd_per_m_output=20.0,
        prices_read="2026-12-16",
        note="Claude Fable 5.2 via OpenRouter, pinned to Anthropic; thinking cannot be turned off; 5.5% top-up fee",
        max_tokens=8192,
        est_output_tokens=800,
    ),
    "or-gpt-6.3-astra": Preset(
        provider="openrouter",
        model="openai/gpt-6.3-astra",
        settings={"reasoning": {"effort": "low"}, "provider": {"only": ["openai"], "allow_fallbacks": False}},
        thinking_off=False,
        batch_usd_per_m_input=4.0,
        batch_usd_per_m_output=20.0,
        prices_read="2026-12-16",
        note="GPT-6.3 Astra via OpenRouter, pinned to OpenAI; reasoning cannot be turned off; 5.5% top-up fee",
        max_tokens=8192,
        est_output_tokens=800,
    ),
    "or-gemini-4-carbon": Preset(
        provider="openrouter",
        model="google/gemini-4-carbon",
        settings={"reasoning": {"effort": "low"}, "provider": {"only": ["google-vertex"], "allow_fallbacks": False}},
        thinking_off=False,
        batch_usd_per_m_input=2.0,
        batch_usd_per_m_output=10.0,
        prices_read="2026-12-16",
        note=(
            "Gemini 4 Carbon via OpenRouter, pinned to Google Vertex (results can take up to 96 hours); "
            "thinking cannot be turned off; 5.5% top-up fee"
        ),
        max_tokens=8192,
        est_output_tokens=800,
    ),
}

# The token counts behind a cost estimate when no request text is at hand: step 3.2 measured prompts of about 560
# tokens and thinking-off answers of about 132; frontier answers run longer, so 300 leaves room.
EST_OUTPUT_TOKENS = 300
CHARS_PER_TOKEN = 3.5  # a conservative rule of thumb for English plus SQL; real counts come back with the answers


def preset_for(model: str) -> Preset:
    if model not in PRESETS:
        known = ", ".join(sorted(PRESETS))
        raise KeyError(f"no preset for {model!r}; known: {known}. Add one to eval/frontier/common.py PRESETS.")
    return PRESETS[model]


def custom_id(index: int) -> str:
    """A batch request id. Question ids can be long, so requests carry a short index and the state file maps it."""
    return f"q{index:06d}"


def system_prompt(variant: str = "normal", allow_abstain: bool = True) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")
    base = prompt.SYSTEM_PROMPT if allow_abstain else prompt.BASELINE_SYSTEM_PROMPT
    return base + (FLAW_CHECK_NOTE if variant == "check-flaws" else "")


def build_items(
    records: list[dict], schemas: dict[str, dict], variant: str = "normal", allow_abstain: bool = True
) -> list[dict]:
    """One item per question: its custom id, question id, and the system and user text of the frozen prompt.

    The user text is exactly what my models see (prompt.build_messages); only the system text can gain the
    flaw-check note.
    """
    items = []
    for i, record in enumerate(records):
        messages = prompt.build_messages(schemas.get(record["schema_id"]), record, allow_abstain=allow_abstain)
        roles = [m["role"] for m in messages]
        if roles != ["system", "user"]:
            raise ValueError(f"expected a system and a user message, got {roles}")
        items.append(
            {
                "custom_id": custom_id(i),
                "question_id": record["question_id"],
                "system": system_prompt(variant, allow_abstain),
                "user": messages[1]["content"],
            }
        )
    return items


def estimate_cost(items: list[dict], preset: Preset, output_tokens: int = EST_OUTPUT_TOKENS) -> dict:
    """Estimated batch cost in US dollars, from the request text and an assumed answer length."""
    input_tokens = sum(len(it["system"]) + len(it["user"]) for it in items) / CHARS_PER_TOKEN
    out = output_tokens * len(items)
    usd = input_tokens / 1e6 * preset.batch_usd_per_m_input + out / 1e6 * preset.batch_usd_per_m_output
    return {"requests": len(items), "input_tokens": round(input_tokens), "output_tokens": out, "usd": round(usd, 2)}


def run_name(model: str, source: str, n: int, variant: str) -> str:
    """runs/frontier/<name>.jsonl: model, question source, count, and prompt variant, like eval/generate.py names."""
    count = f"-n{n}" if n else ""
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    return f"{safe_model}__{source}{count}__{variant}"


def load_keys(path: Path = KEYS_FILE) -> dict[str, str]:
    """KEY=VALUE lines from .env.frontier (blank lines and # comments skipped). The environment wins over the file."""
    found: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            found[key.strip()] = value.strip().strip('"').strip("'")
    for key in list(found):
        if os.environ.get(key):
            found[key] = os.environ[key]
    return found


def require_key(env_name: str, path: Path = KEYS_FILE) -> str:
    value = os.environ.get(env_name) or load_keys(path).get(env_name)
    if not value:
        raise SystemExit(f"{env_name} is not set. Put `{env_name}=...` in {path.name} at the repo root, or export it.")
    return value


def state_path(name: str, out_dir: Path | None = None) -> Path:
    return (out_dir or OUT_DIR) / f"{name}.batch.json"  # read OUT_DIR at call time, so a test can move it


def write_state(name: str, state: dict, out_dir: Path | None = None) -> Path:
    path = state_path(name, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return path


def read_state(name: str, out_dir: Path | None = None) -> dict:
    path = state_path(name, out_dir)
    if not path.is_file():
        raise SystemExit(f"no batch record at {path}; submit the batch first")
    return json.loads(path.read_text(encoding="utf-8"))


def to_row(result: dict, question_id: str, preset: Preset, allow_abstain: bool = True) -> dict:
    """One answer in eval/generate.py's row format, plus the provider's own record of what ran.

    result is a provider module's parsed result: custom_id, text, finish_reason ("stop", "length", or the
    provider's own word such as "refusal"), input_tokens, output_tokens, model_version, error. A failed request
    keeps its row with an empty completion and its error, so the grader counts it as unreadable rather than
    dropping it: a skipped hard question would flatter the model.
    """
    return {
        "question_id": question_id,
        "model": preset.model,
        "lora": None,
        "thinking": not preset.thinking_off,
        "allow_abstain": allow_abstain,
        "sample": 0,
        "completion": result.get("text") or "",
        "completion_tokens": result.get("output_tokens"),
        "finish_reason": result.get("finish_reason") or ("error" if result.get("error") else None),
        "logprob_sum": None,
        "logprob_mean": None,
        "seconds": None,
        "starts_in_thinking": False,  # the APIs return reasoning apart from the text, never inside it
        "provider": preset.provider,
        "model_version": result.get("model_version"),
        "input_tokens": result.get("input_tokens"),
        "error": result.get("error"),
    }
