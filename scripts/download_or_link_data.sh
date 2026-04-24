#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="${1:-}"
TARGET_DIR="${2:-data/lolv1}"

if [[ -z "${SOURCE_DIR}" ]]; then
  echo "Usage: bash scripts/download_or_link_data.sh /path/to/LOL-v1 [target_dir]"
  exit 1
fi

if [[ -e "${TARGET_DIR}" ]]; then
  echo "Target already exists: ${TARGET_DIR}"
  exit 1
fi

mkdir -p "$(dirname "${TARGET_DIR}")"
ln -s "${SOURCE_DIR}" "${TARGET_DIR}"
echo "Linked ${SOURCE_DIR} -> ${TARGET_DIR}"
