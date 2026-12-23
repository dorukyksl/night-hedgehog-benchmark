#!/usr/bin/env bash
# Recreates every number and figure. Needs uv, about 7 GB of downloads and preferably
# an Apple or NVIDIA GPU: the eight training runs take about 3.5 hours on an Apple M4 Pro.
set -euo pipefail
cd "$(dirname "$0")"
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install -q --python .venv/bin/python -e ".[train,dev]"
py=.venv/bin/python
$py -m pytest -q
$py -m nhb.download          # the frozen list in benchmark/frames.csv
$py -m nhb.boxes             # published MegaDetector results
$py -m nhb.zeroshot          # CLIP, no training
for s in 0 1 2; do $py -m nhb.train --recipe base --seed $s; done   # five teachers
$py -m nhb.train --recipe more
$py -m nhb.train --recipe varied
for s in 0 1 2; do $py -m nhb.train --recipe final --seed $s; done  # the network, three times
$py -m nhb.quantize --seed 0 # seed 0 was fixed as the reported model beforehand
$py -m nhb.report
$py -m nhb.figures
