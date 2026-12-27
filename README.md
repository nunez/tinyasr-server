# tinyasr-server

OpenAI-compatible `POST /v1/audio/transcriptions` server over [Telegram's
tinyasr](https://huggingface.co/TelegramMessenger/TinyASR) — INT4-quantized
multilingual ASR (~36 MB per language pack) running fully on-device. Zero
dependencies beyond the tinyasr Rust library; one static binary.

Replaces a 30 B Nemotron Transcribe lane for `~/solana` on jensen: same
request shape, ~100× realtime on Apple Silicon, no speaker diarization.

## Quick start

```bash
./setup.sh              # download models, build, smoke-test on :8095
./setup.sh --service    # …and install the launchd service (macOS)
```

Requires the `hf` CLI and a Rust toolchain. Models land in `models/`
(gitignored): the `en-ru-uk` pack, Silero VAD, tinylid, tinypar.

## API

```bash
curl -F "file=@clip.wav;type=audio/wav" http://localhost:8095/v1/audio/transcriptions
# {"text":"The quick brown fox…","language":"en","duration":2.67}
```

- Audio: 16 kHz mono WAV (any PCM width). Anything else → `415`, which
  OpenAI-shaped clients (e.g. solana's `transcribe_any`) retry after ffmpeg.
- Language is auto-detected per request with tinylid over the loaded packs'
  languages; `model` / `response_format` form fields are accepted and ignored.
- `GET /health` → `{"ok":true}`; `GET /` → loaded packs + library version.

## Adding a language

```bash
hf download TelegramMessenger/TinyASR models/zh.tzf.gz --local-dir .
gunzip models/zh.tzf.gz
# restart the server — every models/*.tzf is loaded as a pack
```

## Run

```bash
./target/release/tinyasr-server [port]   # default 8095, binds 0.0.0.0
```

Logs to stderr: one line per request with detected language, audio length,
and realtime factor.

## License

GPL-3.0-or-later, matching tinyasr and its models.