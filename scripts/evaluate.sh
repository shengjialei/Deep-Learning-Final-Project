#!/usr/bin/env bash
set -eu
source env.sh
python -m src.analyze "$1"
python -m src.diagnose "$1"
python -m src.plot "$1"
