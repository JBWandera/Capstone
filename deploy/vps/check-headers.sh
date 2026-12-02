#!/usr/bin/env bash
# Usage: ./check-headers.sh https://afroviewz.example.com
# Confirms the site, the model and the headers the app needs.
set -euo pipefail
url="${1:?give the site URL}"
echo "Page:";  curl -sI "$url/" | grep -iE "^HTTP|cross-origin"
echo "Model:"; curl -sI "$url/models/afroviewz-nano-roi-int8.onnx" | grep -iE "^HTTP|content-length|cache-control"
echo "Wasm:";  curl -sI "$url/ort/ort-wasm-simd-threaded.jsep.wasm" | grep -iE "^HTTP|content-type"
echo "Map data:"; curl -sI "$url/data/uganda-scan.geojson" | grep -iE "^HTTP|content-type"
