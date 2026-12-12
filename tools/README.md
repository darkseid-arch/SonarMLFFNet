# Maintenance and target-machine tools

- check_source.py: standard-library AST/JSON/HTML/link/hash checks only; no model import, iteration or CUDA.
- check_runtime.py: opt-in compact numerical checks; not executed during preparation.
- embed_prediction.py: embeds existing input/detections into a standalone viewer; no inference or metrics.

Run python tools/check_source.py after edits. It updates SOURCE_CHECKS.json; refresh release hashes before redistributing.
