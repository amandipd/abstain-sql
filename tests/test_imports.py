"""Every CPU-side module imports from a clean checkout.

GPU-side modules (train/grpo_train.py, eval/generate.py) are left out: they will
import TRL and vLLM, which the local environment does not install.
"""

import importlib

import pytest

CPU_MODULES = [
    "data.generator",
    "data.generator.schemas",
    "data.make_splits",
    "checker.execute",
    "checker.bench",
    "checker.answer",
    "checker.testsuite",
    "checker.selfcheck",
    "train.reward",
    "calib.signals",
    "calib.ltt",
    "eval.metrics",
    "eval.baselines",
    "eval.bootstrap",
    "eval.local_gguf",
    "eval.generate",
    "eval.grade",
    "eval.dev_subset",
    "eval.wording_baseline",
    "infra.modal_app",
]


@pytest.mark.parametrize("name", CPU_MODULES)
def test_module_imports(name):
    importlib.import_module(name)
