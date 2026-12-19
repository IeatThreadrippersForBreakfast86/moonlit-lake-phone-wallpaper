#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

out="site-dist"
rm -rf "$out"
mkdir -p "$out/assets/assets"

cp site/worker.js site/manifest.json "$out/"
cp site/public/index.html site/public/styles.css "$out/assets/"
cp output/cover.jpg output/moonlit-lake-wallpaper-1080x2400.mp4 "$out/assets/assets/"

echo "Built $out from site/ and output/."
