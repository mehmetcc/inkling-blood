#!/usr/bin/env bash
set -euo pipefail

REPO="${INKLING_MODEL_REPO:-unsloth/Inkling-2-Mini-GGUF}"
FILE="${INKLING_MODEL_FILE:-Inkling-2-Mini-UD-Q4_K_M.gguf}"
OUT_DIR="${INKLING_MODEL_DIR:-./models}"
OUT_PATH=""
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --quant)
      case "${2:-}" in
        q4|Q4) FILE="Inkling-2-Mini-UD-Q4_K_M.gguf" ;;
        iq4|IQ4) FILE="Inkling-2-Mini-UD-IQ4_XS.gguf" ;;
        nvfp4|NVFP4)
          REPO="ggml-org/Inkling-2-Mini-GGUF"
          FILE="Inkling-2-Mini-NVFP4.gguf"
          ;;
        q3|Q3) FILE="Inkling-2-Mini-UD-Q3_K_XL.gguf" ;;
        *)
          echo "error: unknown --quant '${2:-}' (expected q4, iq4, nvfp4, or q3)" >&2
          exit 2
          ;;
      esac
      shift 2
      ;;
    --repo)
      REPO="${2:-}"
      shift 2
      ;;
    --file)
      FILE="${2:-}"
      shift 2
      ;;
    --out)
      OUT_PATH="${2:-}"
      shift 2
      ;;
    --dir)
      OUT_DIR="${2:-}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      echo "Usage: download-model.sh [--quant q4|iq4|nvfp4|q3] [--repo REPO] [--file FILE] [--dir DIR] [--out PATH] [--dry-run]"
      exit 0
      ;;
    *)
      echo "error: unknown argument '$1'" >&2
      exit 2
      ;;
  esac
done

DEST="${OUT_PATH:-${OUT_DIR}/${FILE}}"
URL="https://huggingface.co/${REPO}/resolve/main/${FILE}"

if [ -s "$DEST" ]; then
  echo "already present: $DEST"
  exit 0
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo "dry-run: would download"
  echo "  url:  $URL"
  echo "  dest: $DEST"
  exit 0
fi

mkdir -p "$(dirname "$DEST")"
echo "Downloading $FILE from $REPO..."
echo "  url:  $URL"
echo "  dest: $DEST"
curl -fL -C - --progress-bar "$URL" -o "${DEST}.part"
mv "${DEST}.part" "$DEST"
echo "done: $DEST"
