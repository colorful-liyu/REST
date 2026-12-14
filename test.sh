#!/usr/bin/env bash
set -euo pipefail
REST_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python3}" "${REST_ROOT}/scripts/generate.py" "$@"
