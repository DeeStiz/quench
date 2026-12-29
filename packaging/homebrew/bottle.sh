#!/bin/sh
# Pack the archive from `make release` as a Homebrew bottle and add it to the formula, so that
# `brew install` never asks for Apple's developer tools.
#
# It installs Quench from a temporary local tap, packs it, installs it again from the bottle, runs the
# formula's test, and removes the tap and the install. It uploads nothing. Run it from the repository root.
set -eu

version=$(cat VERSION)
out=$PWD/build/release
archive=$out/quench-v$version-macos-arm64.tar.gz
formula=$out/quench.rb
# Homebrew uses a bottle on the macOS it names and on every later one. The programs run from 26.2 (Tahoe).
bottle=quench-$version.arm64_tahoe.bottle.tar.gz
url=https://github.com/DeeStiz/quench/releases/download/v$version
tap=quench-release/local
name=$tap/quench

# Leave the rest of this Mac's Homebrew alone. Without NO_AUTOREMOVE, `brew uninstall` also removes
# unrelated packages that it counts as unused.
export HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_AUTOREMOVE=1 HOMEBREW_NO_INSTALL_CLEANUP=1
export HOMEBREW_NO_ENV_HINTS=1

for file in "$archive" "$formula"; do
	[ -f "$file" ] || { echo "missing $file: run make release first" >&2; exit 1; }
done
if brew list --formula quench >/dev/null 2>&1; then
	echo "Homebrew already has quench installed. Uninstall it, then run this again." >&2
	exit 1
fi
if brew tap | grep -qx "$tap"; then
	echo "The tap $tap is left over from another run. Remove it with: brew untap $tap" >&2
	exit 1
fi

work=$(mktemp -d)
cleanup() {
	brew uninstall "$name" >/dev/null 2>&1 || true
	brew untrust --tap "$tap" >/dev/null 2>&1 || true
	brew untap "$tap" >/dev/null 2>&1 || true
	rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

# Homebrew looks in its download cache first, so the archive does not have to be published yet.
seed() {
	path=$(brew --cache "$1" "$name")
	case $path in
	/*) mkdir -p "$(dirname "$path")" && cp "$2" "$path" ;;
	*) echo "brew --cache answered: $path" >&2; exit 1 ;;
	esac
}

# Match DeeStiz/homebrew-tap (GitHub Releases, no GitHub Packages attestations).
brew tap-new --no-git --github-releases "$tap" >/dev/null
tapped=$(brew --repository "$tap")/Formula/quench.rb
cp "$formula" "$tapped"
brew trust --tap "$tap" >/dev/null

echo "== Installing the archive"
seed --build-from-source "$archive"
brew install --build-bottle "$name"

echo "== Packing the bottle"
# The programs do not depend on where Homebrew lives, so the bottle needs no relocation.
(cd "$work" && brew bottle --skip-relocation --no-rebuild --json --root-url="$url" "$name")
tag=$(basename "$work"/quench--*.bottle.json .bottle.json)
tag=${tag##*.}
sed "s/$tag/arm64_tahoe/g" "$work"/quench--*.bottle.json >"$work/tahoe.json"
brew bottle --merge --write --no-commit "$work/tahoe.json" >/dev/null
cp "$work"/quench--*.bottle.tar.gz "$out/$bottle"
brew uninstall "$name"

echo "== Installing the bottle"
seed --force-bottle "$out/$bottle"
brew install --force-bottle "$name"
brew test "$name"
brew audit --strict --formula "$name"
cp "$tapped" "$formula"

echo "== Ready"
echo "$out/$bottle"
echo "$formula"
