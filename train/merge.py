"""Merge a trained LoRA adapter into its base model before any evaluation (plan steps 4.0 and 7.4).

vLLM 0.32.0 silently ignores a LoRA adapter on dense Qwen3.5 models (vLLM issue #49354): it would score the
untrained model under the trained one's name, with no error. So every evaluation runs on a merged model, a full
copy of the base weights with the adapter's low-rank update added in, which vLLM loads like any other model.

    python -m train.merge --base Qwen/Qwen3.5-2B --adapter /outputs/train/smoke_2b_c1/final --out /tmp/merged/smoke
    python -m train.merge --compare runs/zero_shot/BASE.jsonl runs/zero_shot/MERGED.jsonl

The first form writes the merged model, the base model's tokenizer and processor files, and merge_info.json, which
records the base, the adapter and the library versions. The second form is step 7.4's check: the merged model's
answers on the same questions must differ from the base model's, or evaluation is not seeing the adapter.

Three checks make a silent no-op merge fail loudly instead:
- the adapter's adapter_config.json must name the same base model as --base;
- PEFT must load every adapter tensor into the model (strict_adapter_check="error");
- at least one loaded lora_B matrix must be non-zero. PEFT starts lora_B at zero, so an adapter whose tensors never
  reached the model, or one saved before any training step, would merge to the base model unchanged.

Layouts. Qwen3.5 checkpoints are multimodal (Qwen3_5ForConditionalGeneration, text weights under
model.language_model.*), but a trainer may load the text-only class (model.layers.*). I read the adapter's tensor
names from the safetensors header and load the class whose layout matches. A text-only adapter is merged on the
text-only class and its weights are then copied into the full multimodal model, so the saved checkpoint always has
the base model's own architecture: vLLM loads it exactly as it loads the base.

torch, transformers, peft and huggingface_hub are imported only inside merge_adapter(), so the pure helpers test
on the laptop without them.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import struct
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatch
from importlib import metadata
from pathlib import Path

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
MERGE_INFO = "merge_info.json"
# vLLM's greedy decoding is not bit-exact across runs (batching changes the order of floating-point sums), so 1 or 2
# answers in 20 can differ between 2 runs of the same model. A real adapter should move more than that.
DEFAULT_MIN_SHARE = 0.2
LIBRARIES = ("torch", "transformers", "peft", "accelerate", "safetensors", "huggingface_hub")
# The base model's small files (config, tokenizer, processor, chat template, generation config), copied beside the
# merged weights so vLLM finds everything the base had. Weight files and their index are never copied: the merged
# model writes its own.
AUX_PATTERNS = ("*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken")
AUX_EXCLUDED = ("*.index.json", "*.safetensors", "*.bin", "*.pt", "*.pth", MERGE_INFO)
MULTIMODAL_MARKER = ".language_model."


class AdapterMismatch(ValueError):
    """The adapter was trained on a different base model than the one given."""


# --- pure helpers: no torch ---


def normalize_model_id(name: str) -> str:
    """A comparable form of a model id or path: 'Qwen/Qwen3.5-2B', a Hub cache path to it, or a local folder.

    '/cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/abc' -> 'qwen/qwen3.5-2b'. Hub ids compare without
    case. Any other path keeps its full text, so 2 different local folders never compare equal.
    """
    text = str(name).strip().replace("\\", "/").rstrip("/")
    cached = re.search(r"models--([^/]+?)--([^/]+)", text)
    if cached:
        return f"{cached.group(1)}/{cached.group(2)}".lower()
    if re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", text):
        return text.lower()
    return text


def read_adapter_config(adapter_dir: str | Path) -> dict:
    path = Path(adapter_dir) / ADAPTER_CONFIG
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; --adapter must be a folder PEFT saved")
    return json.loads(path.read_text(encoding="utf-8"))


def check_adapter_base(adapter_dir: str | Path, base_model: str) -> dict:
    """Return the adapter's config if it names base_model as its base; raise AdapterMismatch otherwise."""
    config = read_adapter_config(adapter_dir)
    named = config.get("base_model_name_or_path")
    if not named:
        raise AdapterMismatch(f"{Path(adapter_dir) / ADAPTER_CONFIG} names no base_model_name_or_path")
    if normalize_model_id(named) != normalize_model_id(base_model):
        raise AdapterMismatch(
            f"the adapter in {adapter_dir} was trained on {named!r}, not {base_model!r}; "
            "merging it into another model would evaluate the wrong thing"
        )
    return config


def adapter_tensor_names(adapter_dir: str | Path) -> list[str]:
    """The tensor names in adapter_model.safetensors, read from the file's JSON header without loading torch."""
    path = Path(adapter_dir) / ADAPTER_WEIGHTS
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; the merge needs the adapter's safetensors weights")
    with path.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    return sorted(k for k in header if k != "__metadata__")


def adapter_layout(names: Iterable[str]) -> str:
    """'multimodal' if the adapter's tensors sit under model.language_model.*, else 'text'."""
    return "multimodal" if any(MULTIMODAL_MARKER in n for n in names) else "text"


def is_aux_file(name: str) -> bool:
    """Whether a file from the base model's folder is copied beside the merged weights."""
    return any(fnmatch(name, p) for p in AUX_PATTERNS) and not any(fnmatch(name, p) for p in AUX_EXCLUDED)


def library_versions(names: Sequence[str] = LIBRARIES) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def prepare_out_dir(out_dir: Path) -> None:
    """Create out_dir empty. An earlier merge (it holds merge_info.json) is replaced; any other non-empty folder is
    refused, so a typo in --out cannot delete something else."""
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"{out_dir} exists and is not a folder")
        if any(out_dir.iterdir()):
            if not (out_dir / MERGE_INFO).is_file():
                raise FileExistsError(f"{out_dir} is not empty and holds no {MERGE_INFO}; choose another --out")
            shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DiffCheck:
    """Step 7.4's check. True when enough paired answers differ between the base and the merged model."""

    paired: int
    differing: int
    min_share: float
    only_base: int
    only_merged: int

    @property
    def share(self) -> float:
        return self.differing / self.paired if self.paired else 0.0

    @property
    def ok(self) -> bool:
        return self.paired > 0 and self.share >= self.min_share

    def __bool__(self) -> bool:
        return self.ok

    def describe(self) -> str:
        verdict = "PASS" if self.ok else "FAIL"
        unpaired = (
            f"; unpaired rows: {self.only_base} base, {self.only_merged} merged"
            if (self.only_base or self.only_merged)
            else ""
        )
        return (
            f"{verdict}: {self.differing} of {self.paired} answers differ ({self.share:.0%}), "
            f"need at least {self.min_share:.0%}{unpaired}"
        )


def _answers(rows: Iterable[dict]) -> dict[tuple[str, int], str]:
    out = {}
    for r in rows:
        key = (str(r["question_id"]), int(r.get("sample", 0) or 0))
        if key in out:
            raise ValueError(f"2 rows for question {key[0]} sample {key[1]}")
        out[key] = (r.get("completion") or "").strip()
    return out


def answers_differ(
    base_rows: Iterable[dict], merged_rows: Iterable[dict], min_share: float = DEFAULT_MIN_SHARE
) -> DiffCheck:
    """Compare eval/generate.py rows from the base and the merged model, paired by (question_id, sample).

    The merged model passes when at least min_share of the paired completions differ, after trimming whitespace.
    A merge that silently did nothing gives the base model's answers back, so almost none differ.
    """
    if not 0 <= min_share <= 1:
        raise ValueError(f"min_share must be between 0 and 1, not {min_share}")
    base, merged = _answers(base_rows), _answers(merged_rows)
    paired = sorted(base.keys() & merged.keys())
    return DiffCheck(
        paired=len(paired),
        differing=sum(base[k] != merged[k] for k in paired),
        min_share=min_share,
        only_base=len(base.keys() - merged.keys()),
        only_merged=len(merged.keys() - base.keys()),
    )


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --- the merge itself: needs torch, transformers and peft ---


def _base_files_dir(base_model: str) -> Path:
    """A local folder holding the base model's small files: the folder itself, or a Hub download of those files."""
    if Path(base_model).is_dir():
        return Path(base_model)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(base_model, allow_patterns=list(AUX_PATTERNS)))


def _copy_aux_files(src: Path, out_dir: Path) -> list[str]:
    copied = []
    for p in sorted(src.iterdir()):
        if p.is_file() and is_aux_file(p.name):
            # copyfile, not copy2: the Hugging Face cache stores files read-only, and a copied mode would stop
            # the tokenizer's save_pretrained from overwriting tokenizer.json (a non-root machine fails there).
            shutil.copyfile(p, out_dir / p.name)
            copied.append(p.name)
    return copied


def _lora_b_counts(model) -> tuple[int, int]:
    """(LoRA modules, those whose lora_B holds a non-zero value)."""
    total = nonzero = 0
    for module in model.modules():
        lora_b = getattr(module, "lora_B", None)
        if lora_b is None or not hasattr(lora_b, "values"):
            continue
        for layer in lora_b.values():
            total += 1
            nonzero += bool(layer.weight.detach().abs().sum().item() > 0)
    return total, nonzero


def merge_adapter(base_model: str, adapter_dir: str | Path, out_dir: str | Path, dtype: str = "bfloat16") -> Path:
    """Merge the LoRA adapter in adapter_dir into base_model and save the result to out_dir. Returns out_dir.

    Raises AdapterMismatch if the adapter names another base model, and RuntimeError if its weights did not load.
    """
    adapter_dir, out_dir = Path(adapter_dir), Path(out_dir)
    adapter_config = check_adapter_base(adapter_dir, base_model)
    layout = adapter_layout(adapter_tensor_names(adapter_dir))

    import torch
    import transformers
    from peft import PeftModel

    torch_dtype = getattr(torch, dtype, None)
    if not isinstance(torch_dtype, torch.dtype):
        raise ValueError(f"unknown dtype {dtype!r}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    load = {"dtype": torch_dtype, "device_map": {"": device}}

    config = transformers.AutoConfig.from_pretrained(base_model)
    arch = (getattr(config, "architectures", None) or [None])[0]
    full_class = getattr(transformers, arch, None) if arch else None
    if full_class is None:
        full_class = transformers.AutoModelForCausalLM
    # A text-only adapter on a multimodal base: merge on the text-only class, then copy into the full model.
    graft = layout == "text" and arch is not None and not arch.endswith("ForCausalLM")
    load_class = transformers.AutoModelForCausalLM if graft else full_class

    print(f"Loading {base_model} as {load_class.__name__} on {device} ({dtype}); adapter layout: {layout}")
    model = load_class.from_pretrained(base_model, **load)
    peft_model = PeftModel.from_pretrained(model, str(adapter_dir), strict_adapter_check="error")
    lora_modules, lora_nonzero = _lora_b_counts(peft_model)
    if lora_modules == 0 or lora_nonzero == 0:
        raise RuntimeError(
            f"the adapter in {adapter_dir} changed nothing: {lora_modules} LoRA modules, {lora_nonzero} with a "
            "non-zero lora_B. Its weights did not load, or it was saved before any training step."
        )
    merged = peft_model.merge_and_unload()
    loaded_class = type(merged).__name__

    if graft:
        full = full_class.from_pretrained(base_model, **load)
        decoder = getattr(getattr(full, "model", None), "language_model", None)
        if decoder is None or not hasattr(full, "lm_head"):
            raise RuntimeError(f"{full_class.__name__} has no model.language_model and lm_head to copy into")
        decoder.load_state_dict(merged.model.state_dict(), strict=True)
        full.lm_head.load_state_dict(merged.lm_head.state_dict(), strict=True)
        del merged
        merged = full

    prepare_out_dir(out_dir)
    copied = _copy_aux_files(_base_files_dir(base_model), out_dir)
    merged.save_pretrained(str(out_dir))
    transformers.AutoTokenizer.from_pretrained(base_model).save_pretrained(str(out_dir))

    info = {
        "base_model": base_model,
        "adapter": str(adapter_dir),
        "adapter_base_model_name_or_path": adapter_config.get("base_model_name_or_path"),
        "adapter_r": adapter_config.get("r"),
        "adapter_lora_alpha": adapter_config.get("lora_alpha"),
        "adapter_layout": layout,
        "loaded_class": loaded_class,
        "grafted_into": full_class.__name__ if graft else None,
        "saved_architecture": type(merged).__name__,
        "lora_modules": lora_modules,
        "lora_modules_nonzero": lora_nonzero,
        "dtype": dtype,
        "device": device,
        "copied_from_base": copied,
        "versions": library_versions(),
        "merged_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
    }
    (out_dir / MERGE_INFO).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Merged {lora_nonzero} of {lora_modules} LoRA modules into {type(merged).__name__}; wrote {out_dir}")
    return out_dir


# --- command line ---


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", help="the base model the adapter was trained on, e.g. Qwen/Qwen3.5-2B")
    ap.add_argument("--adapter", type=Path, help="the adapter folder (adapter_config.json, adapter_model.safetensors)")
    ap.add_argument("--out", type=Path, help="where to write the merged model")
    ap.add_argument("--dtype", default="bfloat16", help="the merged weights' dtype (default bfloat16)")
    ap.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BASE_JSONL", "MERGED_JSONL"),
        help="step 7.4's check instead of a merge: do the merged model's answers differ from the base model's?",
    )
    ap.add_argument("--min-share", type=float, default=DEFAULT_MIN_SHARE, help="with --compare: share that must differ")
    args = ap.parse_args(argv)
    if args.compare is None and not (args.base and args.adapter and args.out):
        ap.error("give --base, --adapter and --out, or --compare BASE_JSONL MERGED_JSONL")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.compare is not None:
        check = answers_differ(read_jsonl(args.compare[0]), read_jsonl(args.compare[1]), args.min_share)
        print(check.describe())
        return 0 if check.ok else 1
    merge_adapter(args.base, args.adapter, args.out, args.dtype)
    return 0


if __name__ == "__main__":
    sys.exit(main())
