# Shared by jenkins_build.sh and initial_deploy.sh
dataset_info() {   # prints: <status> <version>
  kaggle datasets status "$1" --format "json(status,current_version_number)" | tail -n1 |
    python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["status"], d["current_version_number"])'
}

new_dataset_version() {   # <owner/slug> <file> <message>
  local ds=$1 dir before status now
  dir=$(mktemp -d)
  cp "$2" "$dir/"
  printf '{"id": "%s", "title": "%s"}' "$ds" "${ds#*/}" > "$dir/dataset-metadata.json"
  before=$(dataset_info "$ds" | awk '{print $2}')
  [ -n "$before" ] || { echo "cannot read dataset $ds"; return 1; }
  kaggle datasets version -p "$dir" -m "$3" -t
  for _ in $(seq 90); do
    sleep 10
    read -r status now <<< "$(dataset_info "$ds" || echo 'waiting 0')"
    echo "dataset $ds: $status, version $now"
    if [ "$status" = ready ] && [ "$now" -gt "$before" ]; then rm -rf "$dir"; return 0; fi
    [ "$status" = error ] && break
  done
  echo "dataset $ds did not become ready"; return 1
}

deploy() {   # <image> <tag>
  echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
  docker build -t "$1:$2" -t "$1:latest" .
  docker push "$1:$2"
  docker push "$1:latest"
  docker rm -f food101 2>/dev/null || true
  docker run -d --name food101 --restart always -p 8000:8000 "$1:$2"
  for _ in $(seq 60); do
    sleep 5
    if curl -sf http://localhost:8000/accuracy | grep -q "\"$2\""; then
      docker image prune -f >/dev/null; return 0
    fi
  done
  echo "new container did not start"; docker logs food101; return 1
}
