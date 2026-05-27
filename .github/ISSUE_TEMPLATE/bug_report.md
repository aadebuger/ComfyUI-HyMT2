---
name: Bug report
about: Something doesn't work as expected
title: '[BUG] '
labels: bug
assignees: ''
---

## What happened?

<!-- A clear, specific description. "The translation node hangs" is good.
     "It doesn't work" is not. Include the input that triggered the problem. -->

## What did you expect to happen?

<!-- Optional but useful. -->

## Environment

Please paste the output of:

```bash
/path/to/ComfyUI/.venv/bin/python - <<'PY'
import sys
print("python:", sys.version.split()[0])
for name in ("torch", "transformers", "tokenizers", "accelerate"):
    try:
        m = __import__(name)
        print(f"{name}: {getattr(m, '__version__', '?')}")
    except ImportError as e:
        print(f"{name}: MISSING ({e})")
PY
```

ComfyUI-HyMT2 version (from the load banner): `v0.1.?`

GPU / OS:

## Reproduction

```python
# Minimal workflow JSON or CLI command that reproduces the issue
```

## Relevant logs

```text
# 1. The startup banner from comfy.log:
#     grep "ComfyUI-HyMT2" /path/to/comfy.log
# 2. The traceback or `[hymt2/...]` lines around the failure
# 3. If using the CLI, run with -v / --verbose and paste the stderr output
```

## Already-tried

<!-- Have you read INSTALL_NOTES.md and the README troubleshooting section?
     What did you try? -->

- [ ] I confirmed the load banner is present in `comfy.log`.
- [ ] I ran `scripts/install_deps.sh` and the smoke test passed.
- [ ] I checked `curl /object_info` and both nodes are registered.
- [ ] I cleared `__pycache__` for this pack before retrying.
