#!/bin/bash
# Paste this whole file into Jenkins: Build Steps > Execute shell
set -euo pipefail
export PATH=/opt/kaggle-venv/bin:$PATH
source scripts/lib.sh

APP_URL=http://localhost:8000
IMAGE="$DOCKER_USER/fa23-bcs-015-food101"
KERNEL="$KAGGLE_USERNAME/pdc-a2-train-fa23-bcs-015"

# 1. Which batch did the latest commit add or change?
BATCH=$(git diff --name-only --diff-filter=AMR HEAD~1 HEAD -- data/ | grep -E '\.csv$' | sort | tail -n1 || true)
if [ -z "$BATCH" ]; then echo "no new batch, nothing to do"; exit 0; fi
NAME=$(basename "$BATCH" .csv)
HASH=$(python3 - "$BATCH" <<'PY'
import csv, hashlib, sys
rows = [(r["image_id"].strip(), r["label"].strip())
        for r in csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8-sig"))]
print(hashlib.md5("\n".join(sorted(f"{i},{l}" for i, l in rows)).encode()).hexdigest())
PY
)
echo "batch: $BATCH"
new_dataset_version "$KAGGLE_USERNAME/fa23-bcs-015-batches" "$BATCH" "$NAME build $BUILD_NUMBER"

# 2. Start retraining on Kaggle, T4 x2
sed -i -e "s/^MODEL_VERSION = .*/MODEL_VERSION = \"build-$BUILD_NUMBER\"/" \
       -e "s/^BATCH_NAME = .*/BATCH_NAME = \"$NAME\"/" \
       -e "s/^BATCH_HASH = .*/BATCH_HASH = \"$HASH\"/" kaggle/train.py
PUSH=$(kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4 2>&1)
echo "$PUSH"
echo "$PUSH" | grep -q "successfully pushed"
if echo "$PUSH" | grep -q "not valid dataset sources"; then exit 1; fi

# 3. Poll until the run finishes (40 minute limit)
DEADLINE=$((SECONDS + 2400))
while true; do
  sleep 60
  STATUS=$(kaggle kernels status "$KERNEL" 2>&1 | grep 'has status' | tr 'A-Z' 'a-z' || true)
  echo "$STATUS"
  case "$STATUS" in
    *complete*) break ;;
    *error*|*cancel*) echo "Kaggle run failed"; kaggle kernels logs "$KERNEL" | tail -n 40; exit 1 ;;
  esac
  [ "$SECONDS" -lt "$DEADLINE" ] || { echo "timeout after 40 minutes"; exit 1; }
done

# 4. Download the results
rm -rf out app/model && mkdir -p out app/model
kaggle kernels output "$KERNEL" -p out -o
grep "GPU count" out/*.log || true
python3 -c "import json,sys; sys.exit(json.load(open('out/metrics.json'))['model_version'] != 'build-$BUILD_NUMBER')" \
  || { echo "downloaded output is from an older run"; exit 1; }
cp out/model.pt out/metrics.json app/model/

# 5. Gate: deploy only if strictly better
NEW=$(python3 -c "import json; print(json.load(open('out/metrics.json'))['accuracy'])")
OLD=$(curl -sf --max-time 30 $APP_URL/accuracy | python3 -c "import sys,json; print(json.load(sys.stdin)['accuracy'])" || echo 0)
echo "new accuracy: $NEW   running accuracy: $OLD"
if python3 -c "import sys; sys.exit(not float('$NEW') > float('$OLD'))"; then
  new_dataset_version "$KAGGLE_USERNAME/fa23-bcs-015-ckpt" out/model.pt "build $BUILD_NUMBER"
  deploy "$IMAGE" "build-$BUILD_NUMBER"
  echo "model deployed"
else
  echo "model rejected"
fi
