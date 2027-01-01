#!/bin/bash
# Builds dist/ for Cloudflare Pages: everything in git but the files below.
set -euo pipefail
cd "$(dirname "$0")"

rm -rf dist
mkdir dist
git ls-files -z -- . ':!.gitignore' ':!README.md' ':!serve.py' ':!site.sh' ':!sync-wordsync.sh' \
  ':!selftest.html' ':!heard.html' ':!heard.js' ':!tests' | tar -cf - --null -T - | tar -xf - -C dist

large=$(find dist -type f -size +25600k)
[ -z "$large" ] || { echo "Cloudflare Pages takes no file over 25 MiB: $large" >&2; exit 1; }
du -sh dist
