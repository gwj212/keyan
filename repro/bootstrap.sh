#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
vggt=${1:-/root/vggt}
checkout() {
    local upstream=$1 pin=$2 dest=$3
    if [[ ! -e "$dest" ]]; then
        git clone --no-checkout "$upstream" "$dest"
    fi
    if git -C "$dest" rev-parse --verify HEAD >/dev/null 2>&1 &&
       [[ $(git -C "$dest" rev-parse HEAD) == "$pin" ]]; then
        return
    fi
    git -C "$dest" diff --quiet
    git -C "$dest" diff --cached --quiet
    git -C "$dest" checkout --detach "$pin"
}
pin=$(cat "$root/repro/vggt-commit.txt")
if [[ -e "$vggt" && ! -d "$vggt/.git" ]]; then
    printf 'VGGT path is not a Git checkout: %s\n' "$vggt" >&2
    exit 1
fi
# A new clone has no populated index, so populate it with the pinned revision.
if [[ ! -e "$vggt" ]]; then
    git clone "https://github.com/gwj212/VGGT-G.git" "$vggt"
fi
checkout "https://github.com/gwj212/VGGT-G.git" "$pin" "$vggt"
if git -C "$vggt" apply --reverse --check "$root/repro/vggt-local.patch" 2>/dev/null; then
    printf 'VGGT patch is already applied\n'
else
    git -C "$vggt" apply --check "$root/repro/vggt-local.patch"
    git -C "$vggt" apply "$root/repro/vggt-local.patch"
fi
cp -r -n "$root/repro/vggt-overlay/." "$vggt/"
if [[ -f "$root/repro/mvgen-commit.txt" ]]; then
    dest="$root/candidates/MVGenMaster"
    if [[ ! -e "$dest" ]]; then
        git clone https://github.com/ewrfcas/MVGenMaster.git "$dest"
    fi
    checkout https://github.com/ewrfcas/MVGenMaster.git "$(cat "$root/repro/mvgen-commit.txt")" "$dest"
fi
