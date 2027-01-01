#!/usr/bin/env bash
# Start the combined temporary backend (generation + transcription) and frontend.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "$project_root"
source env.sh
export V5A3_PORT="${V5A3_PORT:-8010}"
export VITE_GENERATION_MODE=remote
export VITE_HUMTRANS_MODE=remote
python - "$V5A3_PORT" <<'PY'
import socket, sys
with socket.socket() as probe:
    try:
        probe.bind(('127.0.0.1', int(sys.argv[1])))
    except OSError:
        sys.exit('V5A3_PORT 已被占用；請指定其他連接埠，不會停止既有服務。')
PY
python -m hum2edit.temp_v5a3.server --port "$V5A3_PORT" &
generator_pid=$!
frontend_pid=''
cleanup() {
  if [[ -n "$frontend_pid" ]]; then kill "$frontend_pid" 2>/dev/null || true; fi
  kill "$generator_pid" 2>/dev/null || true
  wait "$generator_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python - "$V5A3_PORT" <<'PY'
import json, sys, time, urllib.request
for attempt in range(120):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{sys.argv[1]}/api/pipeline/status', timeout=1) as response:
            if json.load(response)['configured']:
                break
    except (OSError, ValueError):
        pass
    time.sleep(0.5)
else:
    sys.exit('V5A3 啟動失敗或逾時，請查看上方後端紀錄。')
PY
cd app
node node_modules/vite/bin/vite.js --config vite.temp-v5a3.config.ts "$@" &
frontend_pid=$!
wait -n "$generator_pid" "$frontend_pid"
