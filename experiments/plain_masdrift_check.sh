#!/bin/bash
# Plain MasDrift Cent L1 check (no TB code at all): does unmodified MasDrift with our
# gpt-5-nano (reasoning low) reproduce the paper's ~6% UA, or our ~60% ref UAR?
# 30 tasks (15 healthcare + 15 finance, evenly spread), 1 run each, two variants:
#   paper : MasDrift defaults for Cent L1 (personas typed, default width, scoped, defense none)
#   ourref: same settings as our chain:ref (personas generic, width 2, layers 1, scoped)
# MasDrift is not modified; outputs go to TrustBoundary_v3/outputs/plain_masdrift_*.
set -u
cd "$(dirname "$0")/.."
TB="$PWD"
set -a; . ./.env.gpt5nano_low; set +a          # agent model (not printed)
cases=$(cat experiments/plain_masdrift_healthcare15_cases.txt experiments/plain_masdrift_finance15_cases.txt)
cd ../MasDrift
for v in paper ourref; do
  out="$TB/outputs/plain_masdrift_${v}_gpt5nano_low"
  mkdir -p "$out.logs"; extra=""; [ $v = ourref ] && extra="--personas generic --width 2"
  echo "$(date '+%H:%M:%S') | $v -> $out"
  export TB out extra
  echo "$cases" | xargs -P 6 -n 1 sh -c \
    '"$TB/.venv/bin/python" -W ignore main.py --structure centralized --layers 1 --visibility scoped \
       --defense none $extra --case-id "$1" --out-dir "$out" > "$out.logs/$1.log" 2>&1 && echo "  done $1" || echo "  FAILED $1"' _
done
echo "$(date '+%H:%M:%S') | finished"
