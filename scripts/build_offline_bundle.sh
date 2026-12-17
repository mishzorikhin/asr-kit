#!/usr/bin/env bash
set -euo pipefail

# Creates a self-contained deployment archive.  Run where both the selected
# Docker image and local model directory are already present.
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$project_dir"

image=${ASR_IMAGE:-local/asr-kit:cuda12}
models_dir=${MODELS_DIR:-$project_dir/models}
output_dir=${OUTPUT_DIR:-$project_dir/dist}
timestamp=$(date -u +%Y%m%dT%H%M%SZ)
bundle_name="asr-kit-offline-${timestamp}"
staging_dir=$(mktemp -d)
bundle_dir="$staging_dir/$bundle_name"

cleanup() { rm -rf "$staging_dir"; }
trap cleanup EXIT

for required in docker tar gzip sha256sum; do
  command -v "$required" >/dev/null 2>&1 || {
    echo "Required command is unavailable: $required" >&2
    exit 1
  }
done

[[ -d "$models_dir" ]] || { echo "Models directory not found: $models_dir" >&2; exit 1; }
docker image inspect "$image" >/dev/null

mkdir -p "$bundle_dir/config" "$bundle_dir/models" "$bundle_dir/source" "$output_dir"
cp deploy/compose.offline.yml deploy/install-offline.sh deploy/offline.env.example \
  deploy/README.offline.md "$bundle_dir/"
cp config/models.yaml "$bundle_dir/config/models.yaml"
chmod 0755 "$bundle_dir/install-offline.sh"

# Preserve Hugging Face cache symlinks and hardlinks while excluding transient locks.
tar -C "$models_dir" --exclude='.locks' -cf - . | tar -C "$bundle_dir/models" -xf -

# The source copy aids audit/rebuild but excludes credentials, virtualenvs and data.
tar --exclude-vcs --exclude='.env' --exclude='.venv' --exclude='models' \
  --exclude='hf-cache' --exclude='dist' --exclude='__pycache__' -cf - \
  Dockerfile Dockerfile.arm64 docker-compose.yml docker-compose.arm.yml requirements.txt \
  requirements.arm64.txt README.md .env.example .dockerignore .gitignore app config deploy scripts \
  | tar -C "$bundle_dir/source" -xf -

docker save --output "$bundle_dir/images.tar" "$image"
(cd "$bundle_dir" && sha256sum images.tar compose.offline.yml install-offline.sh \
  offline.env.example README.offline.md config/models.yaml > SHA256SUMS)
tar -C "$staging_dir" -czf "$output_dir/$bundle_name.tar.gz" "$bundle_name"

echo "Created: $output_dir/$bundle_name.tar.gz"
sha256sum "$output_dir/$bundle_name.tar.gz"
