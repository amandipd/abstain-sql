#!/usr/bin/env bash
# Prepare a rented Linux GPU machine for this repo's jobs (infra/ssh_runner.py runs this after each upload).
# It is safe to run again: every step checks before it acts, and an unchanged uv.lock makes the install a no-op.
#
# What it does, in order:
# 1. Checks that an NVIDIA GPU is visible.
# 2. Creates /outputs and /cache (the same paths as the Modal container, so the job planners are reused) and hands
#    them to the login user. Both live on the machine's disk, so checkpoints and model weights survive a stopped
#    instance if the provider keeps the disk.
# 3. Installs gcc and g++ if missing: Triton, the compiler behind many GPU kernels, builds small C helpers.
# 4. Installs uv at the version that wrote uv.lock, and Python 3.12 through it.
# 5. Installs exactly the packages in uv.lock, with the train extra, into ~/abstain-sql/.venv.
set -euo pipefail

UV_VERSION="0.12.23"   # same pin as infra/modal_app.py and .github/workflows/ci.yml
CODE_DIR="${HOME}/abstain-sql"

echo "== GPU"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found: this machine has no NVIDIA driver, or no GPU attached" >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

echo "== /outputs and /cache"
for d in /outputs /cache; do
  if [ ! -d "$d" ] || [ ! -w "$d" ]; then
    $SUDO mkdir -p "$d"
    $SUDO chown "$(id -u):$(id -g)" "$d"
  fi
done

echo "== compilers"
if ! command -v gcc >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
  $SUDO apt-get update -qq
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc g++
fi

echo "== uv ${UV_VERSION}"
export PATH="${HOME}/.local/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1 || [ "$(uv --version | awk '{print $2}')" != "${UV_VERSION}" ]; then
  curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | sh
fi
uv --version

echo "== packages from uv.lock"
cd "${CODE_DIR}"
# --frozen installs exactly the locked versions without re-resolving; the provider's own package mirror, if any,
# is ignored so the lock is read against the index that wrote it (the same fix as the Modal image).
env -u UV_INDEX_URL -u UV_DEFAULT_INDEX -u UV_EXTRA_INDEX_URL -u PIP_INDEX_URL \
  uv sync --frozen --extra train --no-dev --no-install-project --python 3.12
.venv/bin/python -c "import torch, vllm, trl; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| vllm', vllm.__version__, '| trl', trl.__version__)"
echo "== ready"
