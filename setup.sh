#!/usr/bin/env bash
# setup.sh — download the tinyasr models, build the server, smoke-test it.
#
#   ./setup.sh              download + build + verify on :8095
#   ./setup.sh 9000         same, on another port
#   ./setup.sh --service    also install + load the launchd service (macOS, :8095)
#
# Idempotent: existing model files are kept, the build is incremental.
set -euo pipefail
cd "$(dirname "$0")"

PORT=8095
SERVICE=0
for arg in "$@"; do
  case "$arg" in
    --service) SERVICE=1 ;;
    *) PORT="$arg" ;;
  esac
done

command -v hf >/dev/null || { echo "setup: need the hf CLI (curl -LsSf https://hf.co/cli/install.sh | bash)" >&2; exit 1; }
command -v cargo >/dev/null || { echo "setup: need cargo/rust" >&2; exit 1; }

REPO=TelegramMessenger/TinyASR
mkdir -p models
for f in en-ru-uk.tzf.gz silero_vad.onnx.gz tinylid.bin.gz tinypar.tpar.gz; do
  plain="models/${f%.gz}"
  if [ ! -f "$plain" ]; then
    echo "setup: downloading $f…"
    hf download "$REPO" "models/$f" --local-dir . >/dev/null
  fi
done
for gz in models/*.gz; do
  [ -e "$gz" ] && gunzip -f "$gz"
done
echo "setup: models ready ($(du -sh models | cut -f1))"

echo "setup: building…"
cargo build --release

TEST_PORT=$PORT
if lsof -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
  TEST_PORT=$((PORT + 1000))
  echo "setup: :$PORT already in use — smoke-testing the new binary on :$TEST_PORT instead"
fi
echo "setup: smoke-testing on :$TEST_PORT…"
./target/release/tinyasr-server "$TEST_PORT" &
PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT
ok=0
for _ in $(seq 1 40); do
  curl -sf "http://127.0.0.1:$TEST_PORT/health" >/dev/null && { ok=1; break; }
  sleep 0.5
done
[ "$ok" = 1 ] || { echo "setup: server never became healthy" >&2; exit 1; }

if command -v say >/dev/null && command -v afconvert >/dev/null; then
  tmp=$(mktemp -d)
  say -o "$tmp/t.aiff" "The quick brown fox jumps over the lazy dog."
  afconvert -f WAVE -d LEI16@16000 -c 1 "$tmp/t.aiff" "$tmp/t.wav"
  resp=$(curl -sf -F "file=@$tmp/t.wav;type=audio/wav" "http://127.0.0.1:$TEST_PORT/v1/audio/transcriptions")
  echo "setup: transcription: $resp"
  case "$resp" in *'"text"'*) ;; *) echo "setup: bad response" >&2; exit 1 ;; esac
  rm -rf "$tmp"
else
  echo "setup: (no say/afconvert — skipped the transcription check)"
fi
kill "$PID" 2>/dev/null || true
trap - EXIT

if [ "$SERVICE" = 1 ]; then
  plist="$HOME/Library/LaunchAgents/com.steven.tinyasr-server.plist"
  cp deploy/com.steven.tinyasr-server.plist "$plist"
  launchctl bootout "gui/$(id -u)/com.steven.tinyasr-server" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$plist"
  echo "setup: launchd service loaded (com.steven.tinyasr-server, :8095)"
fi

echo "setup: done. Run with: ./target/release/tinyasr-server $PORT"