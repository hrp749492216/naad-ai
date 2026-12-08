#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-all}
case "$stage" in all|env|data|models|scribe) ;; *) echo 'Usage: scripts/setup.sh [all|env|data|models|scribe]' >&2; exit 2;; esac
if [[ "$stage" == all || "$stage" == env || "$stage" == scribe ]]; then
    for name in baseline cohere; do
        envdir=".venv-$name"
        if [[ ! -x "$envdir/bin/python" ]]; then uv venv --python 3.12 "$envdir"; fi
        uv pip install --python "$envdir/bin/python" -r "requirements/$name.txt"
        uv pip check --python "$envdir/bin/python"
    done
fi
if [[ "$stage" == all || "$stage" == data ]]; then
    rev=cd2ac707ad03cb4d2531f4ec6b90c659bf4357c5
    if [[ ! -e dataset ]]; then
        GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/babylonhealth/primock57.git dataset
    fi
    if [[ ! -d dataset/.git ]]; then echo 'Expected a PriMock57 Git checkout at dataset/.' >&2; exit 1; fi
    git -C dataset lfs install --local
    GIT_LFS_SKIP_SMUDGE=1 git -C dataset checkout --detach "$rev"
    git -C dataset lfs pull
    git -C dataset lfs fsck
fi
if [[ "$stage" == all || "$stage" == models || "$stage" == scribe ]]; then
    .venv-baseline/bin/python scripts/fetch_models.py "$stage"
    ollama pull medgemma2:26b-q4_K_M
    .venv-baseline/bin/python - <<'PY'
import json, urllib.request
from pathlib import Path
expected = json.loads(Path('reference/note-settings.json').read_text())
with urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=10) as response:
    matches = any(m['name'].casefold() == expected['model'].casefold() and m['digest'] == expected['digest']
                  for m in json.load(response)['models'])
if not matches:
    raise SystemExit('The locally served Ollama tag differs from the published manifest digest.')
PY
fi
