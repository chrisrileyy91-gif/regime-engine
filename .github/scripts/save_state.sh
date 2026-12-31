#!/usr/bin/env bash
# Save state files to the snapshots release, one at a time, retrying each.
#
#     RELEASE=snapshots save_state.sh state/regime.json state/history.json ...
#
# `gh release upload --clobber` deletes the old asset before uploading the new one, so an API error
# in between loses the file. Dec 31, 2026: one HTTP 500 there failed the 06:00 publish and dropped
# news_cache.json and claude_fills.json. A repeat upload is safe whether or not the delete landed.
# One file failing does not stop the others; the script exits 1 at the end if any file failed.
set -u
delays=(${SAVE_RETRY_DELAYS:-5 15 30 60})

save() {
  local file=$1 delay
  for delay in "${delays[@]}"; do
    gh release upload "$RELEASE" "$file" --clobber && return 0
    echo "::warning::Saving $file failed; retrying in ${delay}s"
    sleep "$delay"
  done
  gh release upload "$RELEASE" "$file" --clobber
}

failed=()
for file in "$@"; do
  save "$file" || failed+=("$file")
done
if [ "${#failed[@]}" -gt 0 ]; then
  echo "::error::Not saved to the $RELEASE release: ${failed[*]}. Copies are in this run's state-backup artifact."
  exit 1
fi
