#!/bin/bash
# Run ONCE on the VM, from the repo folder, after the first Kaggle run is complete.
# Needs: KAGGLE_USERNAME KAGGLE_KEY DOCKER_USER DOCKER_TOKEN
set -euo pipefail
export PATH=/opt/kaggle-venv/bin:$PATH
source scripts/lib.sh
: "${KAGGLE_USERNAME:?}" "${KAGGLE_KEY:?}" "${DOCKER_USER:?}" "${DOCKER_TOKEN:?}"

rm -rf out app/model && mkdir -p out app/model
kaggle kernels output "$KAGGLE_USERNAME/pdc-a2-train-fa23-bcs-015" -p out -o
cat out/metrics.json
python3 - <<'PY'
import json
m = json.load(open("out/metrics.json"))
assert m["accuracy"] >= 0.70, "accuracy below 0.70: do not deploy"
assert m["gpus"] == 2, "not trained on 2 GPUs"
assert 30 <= m["train_minutes"] <= 90, "train_minutes outside 30-90"
assert m["trained_on_batch"] == "none"
PY
cp out/model.pt out/metrics.json app/model/
new_dataset_version "$KAGGLE_USERNAME/fa23-bcs-015-ckpt" out/model.pt "first training"
deploy "$DOCKER_USER/fa23-bcs-015-food101" build-0
echo "deployed build-0"
