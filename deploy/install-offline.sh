#!/usr/bin/env bash
set -euo pipefail

bundle_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$bundle_dir"

for required in images.tar compose.offline.yml offline.env.example config/models.yaml; do
  if [[ ! -f "$required" ]]; then
    echo "Missing required bundle file: $required" >&2
    exit 1
  fi
done

if [[ ! -d models ]]; then
  echo "Missing required models directory." >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed or is not in PATH." >&2
  exit 1
fi

if [[ -f SHA256SUMS ]] && command -v sha256sum >/dev/null 2>&1; then
  sha256sum --check SHA256SUMS
fi

docker load --input images.tar

if [[ ! -f .env ]]; then
  cp offline.env.example .env
fi

docker compose --env-file .env -f compose.offline.yml up -d
docker compose --env-file .env -f compose.offline.yml ps

echo "ASR Kit is available on port configured by ASR_PORT (default: 8000)."
