#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
# Resumes saved answers. Full runs start only after all 40 pilot responses succeed.
python3 run.py --resume runs/additional-models-pilot-10-2026-10-26-154452 --concurrency 4
python3 run.py --resume runs/qwen-openrouter-full-2026-10-26-154452 --concurrency 4
python3 run.py --resume runs/grok-openrouter-full-2026-10-26-154452 --concurrency 4
python3 run.py --resume runs/llama-openrouter-full-2026-10-26-154452 --concurrency 4
python3 run.py --resume runs/deepseek-openrouter-full-2026-10-26-154452 --concurrency 4
