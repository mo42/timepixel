#!/usr/bin/env bash
# Reproduce everything: data download -> website data. DATASET=oldbailey picks the
# Old Bailey instead of arXiv (see pipeline/corpora.py). Steps are idempotent; pass
# step names to run a subset, e.g. ./run_pipeline.sh project themes evaluate export
set -euo pipefail
cd "$(dirname "$0")/pipeline"
UV="${UV:-uv}"; command -v "$UV" >/dev/null || UV=~/.local/bin/uv
steps=("$@"); [ ${#steps[@]} -eq 0 ] && steps=(fetch sample tokens embed project themes evaluate export)
for s in "${steps[@]}"; do
  echo "=== $s ($(date +%T))"
  "$UV" run python "$s.py"
done
echo "=== done ($(date +%T))"
