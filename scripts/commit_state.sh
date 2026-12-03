#!/bin/bash
# Saves a bot's memory (state/<bot>) back to the repo so the next run remembers it.
set -u
DIR="$1"
git config user.name "trading-bots[bot]"
git config user.email "trading-bots@users.noreply.github.com"
git add "$DIR" 2>/dev/null || exit 0
git diff --cached --quiet && { echo "no state changes"; exit 0; }
git commit -q -m "state: $DIR [skip ci]"
for i in 1 2 3 4 5; do
  git pull -q --rebase origin main && git push -q origin HEAD:main && { echo "state saved"; exit 0; }
  sleep $((i * 3))
done
echo "could not save state after 5 tries"; exit 1
