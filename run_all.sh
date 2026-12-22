#!/usr/bin/env bash
# Recreates every number and figure. Needs uv, about 5 GB of downloads and no GPU
# (an Apple or NVIDIA GPU makes the training step much faster).
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install -q --python .venv/bin/python -e ".[train,dev]"
py=.venv/bin/python
$py -m pytest -q
$py -m nhb.download          # the frozen list in benchmark/frames.csv
$py -m nhb.boxes             # published MegaDetector results
$py -m nhb.zeroshot          # CLIP, no training
for s in 0 1 2; do $py -m nhb.train --seed $s; done
$py -m nhb.quantize --seed 0 # seed 0 was fixed as the reported model beforehand
$py -m nhb.report
$py -m nhb.figures
