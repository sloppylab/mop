#!/bin/sh
# Rebuild v2 classifiers from whatever labels exist. ~10 min on M5. Run from this dir.
set -e; P=.venv/bin/python
$P build_data.py; $P embed.py; $P train_ft.py; $P train_emb.py; $P eval_extra.py >/dev/null; $P summarize.py
