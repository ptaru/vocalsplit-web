#!/bin/bash
# Copies the word aligner and its test songs from the WordSync repository, which has the one version to edit.
#   ./sync-wordsync.sh           copy them here
#   ./sync-wordsync.sh --check   only compare (non-zero if any differ)
# WORDSYNC is its checkout, ../WordSync by default. Without one there is nothing to compare, and --check passes.
set -euo pipefail
cd "$(dirname "$0")"
source=${WORDSYNC:-../WordSync}
songs=tests/cases

if [[ ! -d $source/cases ]]; then
    echo "– aligner: no WordSync checkout at $source" >&2
    [[ ${1:-} == --check ]] && exit 0
    exit 1
fi

different=()
# Copies or compares one file.
one() {
    cmp -s "$1" "$2" && return
    different+=("$2")
    [[ $check == 1 ]] || { mkdir -p "$(dirname "$2")" && cp "$1" "$2"; }
}
check=0
[[ ${1:-} == --check ]] && check=1
for song in "$source"/cases/*.json; do one "$song" "$songs/$(basename "$song")"; done
for song in "$songs"/*.json; do
    [[ -e $song && ! -e $source/cases/$(basename "$song") ]] || continue
    different+=("$song")
    [[ $check == 1 ]] || rm "$song"
done
for file in align.js held.js unpack.js voices.js; do one "$source/web/$file" "$file"; done
if [[ ${#different[@]} == 0 ]]; then
    echo "✓ aligner: the same as WordSync's"
elif [[ $check == 1 ]]; then
    printf "✗ aligner: %s differs from WordSync's\n" "${different[@]}"
    echo "  Make the change in $source, then run ./sync-wordsync.sh"
    exit 1
else
    printf "Copied %s\n" "${different[@]}"
fi
