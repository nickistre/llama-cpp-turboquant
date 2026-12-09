#!/usr/bin/env bash
# Create the release <branch>-<sha9> at SHA, attach every file in DIST,
# then delete all but the newest KEEP releases (and their tags) of the branch.
# Env: API (<server>/api/v1/repos/<owner>/<repo>), TOKEN, BRANCH, SHA, DIST (dist), KEEP (10)
set -euo pipefail
: "${API:?}" "${TOKEN:?}" "${BRANCH:?}" "${SHA:?}"
DIST=${DIST:-dist}
KEEP=${KEEP:-10}
prefix=${BRANCH//\//-}
tag="$prefix-${SHA::9}"

api() { curl -sSf -H "Authorization: token $TOKEN" "$@"; }

# a re-run replaces the release; the tag stays
if old=$(api "$API/releases/tags/$tag" 2>/dev/null); then
    echo "replace release $tag"
    api -X DELETE "$API/releases/$(jq -r .id <<<"$old")"
fi

body=$(jq -n --arg t "$tag" --arg s "$SHA" --arg b "$BRANCH" \
    '{tag_name: $t, target_commitish: $s, name: $t, body: ("Binaries of `" + $b + "` at " + $s + ".")}')
id=$(api -X POST -H "Content-Type: application/json" -d "$body" "$API/releases" | jq -r .id)
echo "created release $tag (id $id)"

for f in "$DIST"/*; do
    name=$(basename "$f")
    echo "upload $name ($(du -h "$f" | cut -f1))"
    api -X POST -F "attachment=@$f" "$API/releases/$id/assets?name=$name" > /dev/null
done

all='[]'
page=1
while :; do
    p=$(api "$API/releases?limit=50&page=$page")
    [ "$(jq length <<<"$p")" -eq 0 ] && break
    all=$(jq -n --argjson a "$all" --argjson b "$p" '$a + $b')
    page=$((page + 1))
done

# the exact pattern keeps main-custom from matching main-upstream-custom
jq -r --arg re "^${prefix}-[0-9a-f]{9}$" --argjson keep "$KEEP" \
    '[.[] | select(.tag_name | test($re))] | sort_by(.id) | reverse | .[$keep:] | .[] | "\(.id) \(.tag_name)"' <<<"$all" |
while read -r rid rtag; do
    echo "prune $rtag"
    api -X DELETE "$API/releases/$rid"
    api -X DELETE "$API/tags/$rtag"
done
