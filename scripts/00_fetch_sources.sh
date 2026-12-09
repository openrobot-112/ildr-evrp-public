#!/usr/bin/env bash
# Verify that the licensed sources are present and unmodified.
# This script does not download anything: the three datasets are obtained from
# their providers under their own terms. It checks the
# files you placed under data/raw/ against checksums.sha256 and prints what is
# missing, so that a reviewer can tell a "missing input" run from a failed one.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"
SUMS="$ROOT/checksums.sha256"

echo "== expected inputs =="
printf '  %-28s %s\n' "data/raw/lade/"        "LaDe delivery records (6 months)"
printf '  %-28s %s\n' "data/raw/amazon_lmrrc/" "Amazon-LMRRC routes, stops, packages"
printf '  %-28s %s\n' "data/raw/largest/"      "LargeST flow, sensor metadata, adjacency"

missing=0
for d in lade amazon_lmrrc largest; do
  if [ -d "$RAW/$d" ] && [ -n "$(ls -A "$RAW/$d" 2>/dev/null)" ]; then
    echo "[ok]   $d"
  else
    echo "[MISS] $d"; missing=1
  fi
done

echo
echo "== checksum verification =="
if command -v sha256sum >/dev/null 2>&1; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
if [ -f "$SUMS" ]; then
  ( cd "$ROOT" && $SUM -c "$SUMS" --ignore-missing ) || true
else
  echo "no checksums.sha256 found; generate one with: find . -type f -not -path './.git/*' -exec shasum -a 256 {} + > checksums.sha256"
fi

echo
if [ "$missing" -eq 1 ]; then
  echo "Some sources are missing. The pipeline can still be exercised with the bundled demo source:"
  echo "  python scripts/05_make_demo_source.py && python scripts/10_build_graphs.py"
fi
