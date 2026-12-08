#!/usr/bin/env bash
# Download Copernicus GLO-90 DEM tiles (public AWS open data) covering the Egyptian Nile.
set -u
OUT=${1:-data_cache/dem90}
mkdir -p "$OUT"
for lat in 23 24 25 26 27 28 29 30 31; do
  for lon in 029 030 031 032; do
    n="Copernicus_DSM_COG_30_N${lat}_00_E${lon}_00_DEM"
    f="$OUT/$n.tif"
    [ -s "$f" ] && continue
    code=$(curl -s -o "$f" -w "%{http_code}" "https://copernicus-dem-90m.s3.amazonaws.com/$n/$n.tif")
    if [ "$code" != "200" ]; then rm -f "$f"; echo "missing $n ($code)"; else echo "ok $n"; fi
  done
done
