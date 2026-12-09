#!/bin/bash
# Repete o download até completar e depois roda o pipeline inteiro (retomável).
cd "$(dirname "$0")" || exit 1
until [ -f state/s01_download.done ]; do
  if caffeinate -i .venv/bin/python -u src/s01_download.py >> logs/s01_download.log 2>&1; then
    echo "{\"t\": \"$(date '+%Y-%m-%d %H:%M:%S')\"}" > state/s01_download.done
  else
    echo "$(date '+%H:%M:%S') download incompleto, repetindo em 2 min" >> logs/run_all.out; sleep 120
  fi
done
./run_all.sh
