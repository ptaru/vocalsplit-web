#!/bin/bash
# Builds dist/ for Cloudflare Pages: everything in git but the files below.
set -euo pipefail
cd "$(dirname "$0")"

rm -rf dist
mkdir dist
git ls-files -z -- . ':!.gitignore' ':!README.md' ':!serve.py' ':!site.sh' ':!sync-wordsync.sh' \
  ':!selftest.html' ':!heard.html' ':!heard.js' ':!tests' | tar -cf - --null -T - | tar -xf - -C dist

# The menu shows which commit the site was built from.
commit=$(git rev-parse --short HEAD)
sed "s|<div id=\"commit\"></div>|<div id=\"commit\">VocalSplit (<a href=\"https://github.com/ptaru/vocalsplit-web\" target=\"_blank\" rel=\"noopener\">$commit</a>)</div>|" index.html > dist/index.html
grep -q ">$commit</a>)" dist/index.html || { echo "index.html has no place for the commit" >&2; exit 1; }

large=$(find dist -type f -size +25600k)
[ -z "$large" ] || { echo "Cloudflare Pages takes no file over 25 MiB: $large" >&2; exit 1; }
du -sh dist
