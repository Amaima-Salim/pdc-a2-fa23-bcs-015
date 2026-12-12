#!/bin/bash
# Run ONCE before the first training: creates the two private Kaggle datasets.
set -euo pipefail
export PATH=/opt/kaggle-venv/bin:$PATH
: "${KAGGLE_USERNAME:?}" "${KAGGLE_KEY:?}"
for s in fa23-bcs-015-batches fa23-bcs-015-ckpt; do
  d=$(mktemp -d)
  echo "placeholder" > "$d/readme.txt"
  printf '{"id": "%s/%s", "title": "%s", "licenses": [{"name": "CC0-1.0"}]}' \
    "$KAGGLE_USERNAME" "$s" "$s" > "$d/dataset-metadata.json"
  kaggle datasets create -p "$d"
done
