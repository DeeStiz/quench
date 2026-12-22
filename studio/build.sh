#!/bin/sh
set -eu
archive=${SAND3D_ARCHIVE:-"$HOME/.local/share/dust-build/sandflow.tar.gz"}
if [ ! -f "$archive" ]; then
  echo "Set SAND3D_ARCHIVE to the Sand3D 1.7.0 tarball (see docs/studio.md)." >&2
  exit 1
fi
hash=$(shasum -a 256 "$archive" | cut -d' ' -f1)
test "$hash" = eee99860c0bfac8a7a7419487362578ad377a3fd4dc6c82ec6ee581ab60d8b97 || {
  echo "Unexpected Sand3D archive" >&2
  exit 1
}
stage=$(mktemp -d "$PWD/build/studio.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/Quench 3D.app"
res="$app/Contents/Resources"
mkdir -p "$res" "$app/Contents/MacOS"
root=sand3d-9b1e7c579788c2c41445a830764e47549ee5115f
tar -xzf "$archive" -C "$res" --strip-components 1 "$root/src/sand3d" "$root/LICENSE"
cp studio/Info.plist "$app/Contents/"
cp studio/geometry.py studio/blender.sb studio/Preview.metal studio/AppIcon.icns "$res/"
xcrun swiftc -parse-as-library -swift-version 6 -target arm64-apple-macos15.0 -O -whole-module-optimization studio/*.swift -o "$app/Contents/MacOS/Quench3D"
codesign -s - --force "$app"
if [ -d 'build/Quench 3D.app' ]; then mv 'build/Quench 3D.app' "$stage/old.app"; fi
mv "$app" build/
