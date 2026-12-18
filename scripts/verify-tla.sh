#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BUNDLED_BUN="/var/lib/openbot/.config/OpenBot/provider-runtimes/bun/linux-x64/1.4.5/bin"
if ! command -v bunx >/dev/null 2>&1 && [ -d "$BUNDLED_BUN" ]; then
    export PATH="$BUNDLED_BUN:$PATH"
fi

if ! command -v bunx >/dev/null 2>&1; then
    echo "error: bunx is required to run everystate" >&2
    exit 1
fi

shopt -s nullglob
specs=(specs/*.tla)
if [ ${#specs[@]} -eq 0 ]; then
    echo "no TLA+ specs yet"
    exit 0
fi

for spec in "${specs[@]}"; do
    bunx everystate@0.4.6 -workers auto "$spec"
done
