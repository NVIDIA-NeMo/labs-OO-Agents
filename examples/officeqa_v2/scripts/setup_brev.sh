#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run from a Brev Launchable in VM Mode after cloning the repository.
set -euo pipefail
umask 077

example_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$example_dir"
if [[ "$(uname -s)/$(uname -m)" != Linux/x86_64 ]]; then
  echo 'Run this setup command on a Linux x86_64 Brev VM.' >&2
  exit 1
fi

uv_dir="$example_dir/data/.officeqa-bin"
export PATH="$uv_dir:$PATH"
if [[ ! -x "$uv_dir/uv" ]]; then
  installer="$(mktemp)"
  trap 'rm -f "$installer"' EXIT
  curl --fail --silent --show-error --location https://astral.sh/uv/0.11.32/install.sh --output "$installer"
  UV_UNMANAGED_INSTALL="$uv_dir" sh "$installer"
fi
uv sync --frozen --no-dev --python 3.12

env_args=()
if [[ -f .env ]]; then
  env_args=(--env-file .env)
fi
mkdir -p data/notebook-logs
log_dir=data/notebook-logs
exec 9>"$log_dir/bootstrap.lock"
flock 9

# The notebook waits for this transfer if it outlasts Jupyter startup.
if [[ ! -s "$log_dir/index.pid" ]] || ! kill -0 "$(cat "$log_dir/index.pid")" 2>/dev/null; then
  nohup uv run --frozen --no-sync --no-dev "${env_args[@]}" python notebooks/notebook_setup.py fetch-index \
    </dev/null >"$log_dir/index.log" 2>&1 9>&- &
  echo "$!" >"$log_dir/index.pid"
fi

port="${OFFICEQA_JUPYTER_PORT:-8888}"
if [[ ! -s "$log_dir/jupyter.pid" ]] || ! kill -0 "$(cat "$log_dir/jupyter.pid")" 2>/dev/null; then
  jupyter_options=()
  if (( EUID == 0 )); then
    jupyter_options=(--allow-root)
  fi
  nohup uv run --frozen --no-sync --no-dev "${env_args[@]}" \
    --with 'jupyterlab==4.5.1' --with 'ipykernel==7.1.0' python -m jupyterlab \
    --no-browser --ip=127.0.0.1 --port="$port" --ServerApp.port_retries=0 \
    --ServerApp.root_dir="$example_dir" --LabApp.default_url=/lab/tree/notebooks/officeqa_pro_v2.ipynb \
    "${jupyter_options[@]}" </dev/null >"$log_dir/jupyter.log" 2>&1 9>&- &
  echo "$!" >"$log_dir/jupyter.pid"
fi

for _ in {1..90}; do
  if ! kill -0 "$(cat "$log_dir/jupyter.pid")" 2>/dev/null; then
    break
  fi
  if curl --fail --silent --max-time 2 "http://127.0.0.1:$port/login" --output /dev/null; then
    echo "Jupyter is ready on port $port. Its private URL is in $log_dir/jupyter.log."
    echo "Index download status is in $log_dir/index.log."
    exit 0
  fi
  sleep 2
done
echo "Jupyter did not become ready. Check $log_dir/jupyter.log and rerun setup." >&2
exit 1
