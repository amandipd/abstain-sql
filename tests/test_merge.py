"""train/merge.py's pure parts: the adapter's base check, its tensor layout, the out-folder guard, and step 7.4's
check that the merged model answers differently from the base model. None of this imports torch."""

import json
import struct

import pytest

from train import merge as mg


def _adapter(path, base="Qwen/Qwen3.5-2B", names=("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",)):
    path.mkdir(parents=True, exist_ok=True)
    config = {"base_model_name_or_path": base, "r": 16, "peft_type": "LORA"} if base is not None else {"r": 16}
    (path / mg.ADAPTER_CONFIG).write_text(json.dumps(config))
    header = {n: {"dtype": "BF16", "shape": [1, 1], "data_offsets": [2 * i, 2 * i + 2]} for i, n in enumerate(names)}
    header["__metadata__"] = {"format": "pt"}
    blob = json.dumps(header).encode()
    (path / mg.ADAPTER_WEIGHTS).write_bytes(struct.pack("<Q", len(blob)) + blob + b"\0" * (2 * len(names)))
    return path


def test_no_torch_import():
    """merge.py imports torch, transformers and peft only inside merge_adapter()."""
    src = mg.__file__
    top = [line for line in open(src, encoding="utf-8") if line.startswith(("import ", "from "))]
    assert not any(lib in line for line in top for lib in ("torch", "transformers", "peft", "huggingface_hub"))


def test_adapter_base_matches(tmp_path):
    a = _adapter(tmp_path / "a")
    assert mg.check_adapter_base(a, "Qwen/Qwen3.5-2B")["r"] == 16
    assert mg.check_adapter_base(a, "qwen/qwen3.5-2b")  # Hub ids ignore case
    cached = _adapter(tmp_path / "c", base="/cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/abc123/")
    assert mg.check_adapter_base(cached, "Qwen/Qwen3.5-2B")


def test_adapter_base_mismatch_fails_loudly(tmp_path):
    with pytest.raises(mg.AdapterMismatch, match="Qwen3.5-0.8B"):
        mg.check_adapter_base(_adapter(tmp_path / "a", base="Qwen/Qwen3.5-0.8B"), "Qwen/Qwen3.5-2B")
    with pytest.raises(mg.AdapterMismatch, match="names no base"):
        mg.check_adapter_base(_adapter(tmp_path / "b", base=None), "Qwen/Qwen3.5-2B")
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        mg.check_adapter_base(tmp_path / "empty", "Qwen/Qwen3.5-2B")
    # 2 different local folders never compare equal by their last parts
    assert mg.normalize_model_id("/a/Qwen/Qwen3.5-2B") != mg.normalize_model_id("/b/Qwen/Qwen3.5-2B")


def test_adapter_layout_from_safetensors_header(tmp_path):
    text = _adapter(tmp_path / "t")
    assert mg.adapter_tensor_names(text) == ["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    assert mg.adapter_layout(mg.adapter_tensor_names(text)) == "text"
    mm = _adapter(tmp_path / "m", names=("base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight",))
    assert mg.adapter_layout(mg.adapter_tensor_names(mm)) == "multimodal"
    (text / mg.ADAPTER_WEIGHTS).unlink()
    with pytest.raises(FileNotFoundError, match="safetensors"):
        mg.adapter_tensor_names(text)


def test_aux_files():
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "merges.txt"]:
        assert mg.is_aux_file(name), name
    for name in ["model.safetensors", "model.safetensors.index.json", "merge_info.json", "README.md"]:
        assert not mg.is_aux_file(name), name


def test_prepare_out_dir(tmp_path):
    out = tmp_path / "merged"
    mg.prepare_out_dir(out)
    assert out.is_dir()
    (out / mg.MERGE_INFO).write_text("{}")
    (out / "model.safetensors").write_text("old")
    mg.prepare_out_dir(out)  # an earlier merge is replaced
    assert not any(out.iterdir())
    (out / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError):
        mg.prepare_out_dir(out)  # anything else is never deleted


def _rows(completions, sample=0):
    return [{"question_id": f"q{i}", "sample": sample, "completion": c} for i, c in enumerate(completions)]


def test_answers_differ_passes_when_the_adapter_changed_the_answers():
    base = _rows([f"answer {i}" for i in range(20)])
    merged = _rows([f"answer {i}" if i < 12 else f"other {i}" for i in range(20)])
    check = mg.answers_differ(base, merged)
    assert check.paired == 20 and check.differing == 8 and check.share == pytest.approx(0.4)
    assert check and check.ok
    assert "PASS" in check.describe()


def test_answers_differ_fails_on_a_silent_no_op():
    base = _rows([f"answer {i}" for i in range(20)])
    same = _rows([f"  answer {i}\n" if i else "changed" for i in range(20)])  # whitespace alone is no difference
    check = mg.answers_differ(base, same)
    assert check.differing == 1 and not check
    assert "FAIL" in check.describe()
    assert mg.answers_differ(base, same, min_share=0.05).ok


def test_answers_differ_pairs_by_question_and_sample():
    base = _rows(["a", "b"]) + _rows(["c"], sample=1)
    merged = _rows(["a", "x", "extra"])
    check = mg.answers_differ(base, merged, min_share=0.5)
    assert (check.paired, check.differing, check.only_base, check.only_merged) == (2, 1, 1, 1)
    assert check.ok
    assert not mg.answers_differ([], merged)  # nothing paired never passes
    with pytest.raises(ValueError, match="2 rows"):
        mg.answers_differ(_rows(["a"]) + _rows(["b"]), merged)
    with pytest.raises(ValueError):
        mg.answers_differ(base, merged, min_share=2)


def test_cli_compare(tmp_path, capsys):
    b, d = tmp_path / "base.jsonl", tmp_path / "merged.jsonl"
    b.write_text("\n".join(json.dumps(r) for r in _rows(["a", "b", "c", "d"])) + "\n")
    d.write_text("\n".join(json.dumps(r) for r in _rows(["a", "B", "C", "d"])) + "\n")
    assert mg.main(["--compare", str(b), str(d)]) == 0
    assert "2 of 4 answers differ" in capsys.readouterr().out
    assert mg.main(["--compare", str(b), str(b)]) == 1


def test_cli_needs_all_merge_arguments():
    with pytest.raises(SystemExit):
        mg.parse_args(["--base", "Qwen/Qwen3.5-2B", "--adapter", "x"])
    args = mg.parse_args(["--base", "Qwen/Qwen3.5-2B", "--adapter", "a", "--out", "o"])
    assert (args.base, args.dtype) == ("Qwen/Qwen3.5-2B", "bfloat16")


def test_copy_aux_files_leaves_copies_writable(tmp_path):
    """The Hugging Face cache stores files read-only; a copy that kept that mode broke the tokenizer save on a
    non-root machine (Thunder Compute, 2026-12-17)."""
    import os
    import stat

    from train.merge import _copy_aux_files

    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    cached = src / "tokenizer.json"
    cached.write_text("{}", encoding="utf-8")
    os.chmod(cached, stat.S_IREAD)
    try:
        assert "tokenizer.json" in _copy_aux_files(src, out)
        (out / "tokenizer.json").write_text('{"saved": true}', encoding="utf-8")  # raises if read-only
    finally:
        os.chmod(cached, stat.S_IREAD | stat.S_IWRITE)
