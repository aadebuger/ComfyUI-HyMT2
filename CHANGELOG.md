# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] — 2026-05-26

### Fixed
- **CLI race condition on cached prompts.** The v0.1.1 client opened the
  WebSocket AFTER submitting the prompt, which meant a cache-hit prompt
  (instant completion via `execution_cached`) could finish in milliseconds
  before the WS even connected. The client then blocked on `ws.recv()`
  forever, seeing only the initial `status` message with
  `queue_remaining=0`. v0.1.2:
  1. Connects the WebSocket BEFORE calling `/prompt`, so the server's
     broadcast lands in our socket buffer.
  2. Polls `/history` immediately after submit — instant cache hits return
     without ever entering the WS loop.
  3. On any `status` message with `queue_remaining=0`, cross-checks
     `/history` for our prompt_id (belt-and-suspenders against subtler
     timing variations).

### Added
- **Offline test suite under `tests/`** — 39 tests covering prompt
  templates, terminology parser, and CLI WS protocol handling. Runs in
  <100 ms, no torch / transformers / ComfyUI required.
- **GitHub Actions CI** (`.github/workflows/ci.yml`) runs the test suite
  on every push across Python 3.10 / 3.11 / 3.12 / 3.13.
- **Defensive top-level `__init__.py`** — if `torch` / `transformers` /
  `accelerate` are missing, the pack loads with a clear warning and
  empty node mappings instead of taking down ComfyUI startup with a
  traceback.
- Issue / PR templates under `.github/`.
- Polished README with badges, table of contents, and reorganized flow.

## [0.1.1] — 2026-05-26

### Fixed
- **CLI WebSocket completion detection.** Modern ComfyUI emits
  `execution_success` as the completion signal, and on fully-cached paths
  skips the legacy `executing/node=null` marker entirely. The v0.1.0 client
  only listened for the legacy marker, so cached-prompt runs blocked on
  `ws.recv()` until `--ws-recv-timeout` fired. v0.1.1 also handles
  `execution_error`, `execution_cached`, and the older `executing/node=null`
  path, with strict per-prompt-id filtering so concurrent prompts don't
  cross-trigger.
- CLI now performs a final `/history` fetch regardless of which completion
  signal arrived — outputs are only guaranteed to be in `/history`, not in
  the WS stream.
- On `WebSocketConnectionClosedException`, fall through to `/history`
  polling instead of crashing.

### Added
- `-v` / `--verbose` flag on both `hymt2_cli.py` and `hymt2_batch.py` to
  print every received WebSocket message and the final `/history` status.
  Useful when debugging future protocol drift.
- `scripts/install_deps.sh` now ends with an import smoke test that fails
  loudly if `transformers`, `accelerate`, `tokenizers`, or `torch` didn't
  install correctly (preventing the kind of silent-fail accelerate miss
  seen during v0.1.0 deployment).

## [0.1.0] — 2026-05-26

### Added
- Initial release.
- `HyMT2Loader` node — loads `tencent/Hy-MT2-1.8B` (or the 7B / 30B-A3B variants
  via `model_path`), bf16 by default, with a process-global model cache and
  optional eviction of stale entries.
- `HyMT2Translate` node — single-shot translation with all seven prompt templates
  from the model card (default / terminology / style / background). Supports
  both English and Chinese prompt languages with index-aligned language lists.
- `cli/hymt2_cli.py` — single-shot CLI (套路 A). Accepts inline text, file path,
  or stdin. Optional `--dump-workflow` for UI debugging.
- `cli/hymt2_batch.py` — JSON batch CLI (套路 C). Resumable (skips existing
  outputs unless `--force`), CJK-safe filenames, automatic retries.
- `scripts/install_deps.sh` — uv install with override file for Py 3.13 wheels.
- Example workflows (`example_workflows/`).
