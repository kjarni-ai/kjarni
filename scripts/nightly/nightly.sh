#!/usr/bin/env bash
#
# The nightly run: tests origin/main in a checkout of its own and pushes the
# report to the `test-results` branch. On Sundays it also measures coverage and
# pushes that to the `coverage` branch.
#
#   scripts/nightly/nightly.sh              # what the timer runs
#   scripts/nightly/nightly.sh --coverage   # the weekly run, now
#
# The checkout is ~/.cache/kjarni-nightly; its .test-logs keep the last run.
# kjarni-nightly.timer in this folder runs it at 01:00; see TESTING.md to
# enable it.
set -uo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="${HOME}/.cache/kjarni-nightly"

coverage=0
[ "$(date +%u)" = 7 ] && coverage=1
[ "${1:-}" = "--coverage" ] && coverage=1

if [ ! -d "$WORK/.git" ] && [ ! -f "$WORK/.git" ]; then
    git -C "$REPO" worktree add --detach "$WORK" origin/main || exit 1
fi
cd "$WORK" || exit 1
git fetch --quiet origin main && git checkout --quiet --detach FETCH_HEAD || exit 1

args=(--publish)
[ "$coverage" = 1 ] && args+=(--coverage)
exec ./test-everything.sh "${args[@]}"
