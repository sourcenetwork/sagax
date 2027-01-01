#!/usr/bin/env bash
# Makes the GitHub release of a version tag, as the Release workflow does when `cargo release
# --execute` pushes one.
#   bash .github/workflows/release.sh v0.1.0             makes the release (needs GH_TOKEN)
#   bash .github/workflows/release.sh v0.1.0 --dry-run   prints its name and notes only
#   bash .github/workflows/release.sh v0.1.0 --check     checks CHANGELOG.md only (release.toml, ci/version_only.py)
# The release is named after the tag. Its notes are the version's section of CHANGELOG.md (the
# `## ` heading that names exactly this version, to the next one) and every commit since the previous
# version tag, with a link to the whole diff. A tag with a pre-release part (v0.2.0-rc.1) makes a
# pre-release. A release that exists already is left as it is.
#
# The release is made in one call, notes included, and only when all of this holds; otherwise
# nothing is made and the run fails saying which part is missing:
#   - CHANGELOG.md has a section for the version, short enough for a release's notes;
#   - every published crate of the workspace has the tag's version;
#   - every one of them is on crates.io at that version.
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
tag="${1:?usage: release.sh <tag> [--dry-run|--check]}"
mode="${2:-}"
version="${tag#v}"
repo="${GITHUB_REPOSITORY:-sourcenetwork/sagax}"
# A release's notes hold at most 125000 characters.
most=120000

pattern="$(printf '%s' "$version" | sed 's/[.+]/[&]/g')"
# No version character may follow, so a release candidate's section is not the final version's.
section="$(awk -v re="(^|[^0-9.])${pattern}([^0-9A-Za-z.+-]|\$)" '
  /^## / { if (on) exit; if ($0 ~ re) { on = 1; next } }
  on' "$here/CHANGELOG.md")"
if [ -z "$section" ]; then
  echo "CHANGELOG.md has no section for $version: add a '## $version' section, then release." >&2
  exit 1
fi
if [ "${#section}" -gt "$most" ]; then
  echo "The CHANGELOG.md section for $version has ${#section} characters and a release's notes hold $most: shorten it." >&2
  exit 1
fi
[ "$mode" = "--check" ] && exit 0

# The published crates (not `publish = false`) and their versions, one `name version` per line.
crates="$(cargo metadata --no-deps --format-version 1 --manifest-path "$here/Cargo.toml" \
  | jq -r '.packages[] | select(.publish == null or (.publish | length > 0)) | "\(.name) \(.version)"')"
other="$(awk -v v="$version" '$2 != v { printf "%s%s is %s", sep, $1, $2; sep = ", " }' <<<"$crates")"
if [ -n "$other" ]; then
  echo "The tag $tag does not match the workspace: $other." >&2
  exit 1
fi

# Before the tag exists (a dry run ahead of the release) the notes are those of HEAD.
if git -C "$here" rev-parse -q --verify "refs/tags/$tag" >/dev/null; then
  to="$tag" before="$tag^"
elif [ "$mode" = "--dry-run" ]; then
  to=HEAD before=HEAD
else
  echo "There is no tag $tag in this checkout: fetch the tags, then run again." >&2
  exit 1
fi
prev="$(git -C "$here" describe --tags --abbrev=0 --match 'v[0-9]*' "$before" 2>/dev/null || true)"
range="$to"
[ -n "$prev" ] && range="$prev..$to"

notes="$(mktemp)"
trap 'rm -f "$notes"' EXIT
{
  printf '%s\n\n## Changes\n\n' "$section"
  # The commit list takes what the section leaves of the notes; past that it stops and says how
  # many commits it left out, and the link below has them all.
  git -C "$here" log --no-merges --format='- %s (%h)' "$range" | awk -v room="$((most - ${#section}))" '
    { n = length($0) + 1 }
    !cut && used + n <= room { used += n; print; next }
    { cut = 1; left++ }
    END { if (left) printf "- ... and %d more commits, in the link below\n", left }'
  if [ -n "$prev" ]; then
    printf '\nFull diff: https://github.com/%s/compare/%s...%s\n' "$repo" "$prev" "$tag"
  else
    printf '\nFull history: https://github.com/%s/commits/%s\n' "$repo" "$tag"
  fi
} > "$notes"

pre=()
case "$version" in *-*) pre=(--prerelease) ;; esac
if [ "$mode" = "--dry-run" ]; then
  echo "title: $tag ${pre[*]}"
  cat "$notes"
  exit 0
fi

if gh release view "$tag" >/dev/null 2>&1; then
  echo "the release of $tag exists; left as it is"
  exit 0
fi

# The path of a crate in the crates.io index.
index_path() {
  local n; n="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "${#n}" in
    1|2) echo "${#n}/$n" ;;
    3) echo "3/${n:0:1}/$n" ;;
    *) echo "${n:0:2}/${n:2:2}/$n" ;;
  esac
}
# `cargo release` pushes the tag after the last crate is published, so this holds at the first
# look; the index can trail a publish by a little, so it is asked again for up to 5 minutes.
deadline=$((SECONDS + 300))
wait=5
while :; do
  missing=""
  while read -r name _; do
    curl -fsSL --retry 3 "https://index.crates.io/$(index_path "$name")" 2>/dev/null \
      | jq -e --arg v "$version" 'select(.vers == $v)' >/dev/null || missing="$missing $name"
  done <<<"$crates"
  [ -z "$missing" ] && break
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "Not on crates.io at $version:$missing. Publish them, then run this job again." >&2
    exit 1
  fi
  sleep "$wait"
  wait=$((wait * 2 > 60 ? 60 : wait * 2))
done

gh release create "$tag" --verify-tag --title "$tag" --notes-file "$notes" "${pre[@]}"
echo "released $tag"
