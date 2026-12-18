#!/bin/zsh
# Package dist/"Arena Bot.app" for a GitHub release (local files only; uploads nothing).
#
#   release/make_release.sh [VERSION]       # default: version from the built app's Info.plist
#
# Produces in dist/release/:
#   Arena-Bot-<version>-macOS.zip     ditto -c -k --keepParent (keeps signature and symlinks)
#   Arena-Bot-<version>-macOS.dmg     compressed disk image with an /Applications shortcut and the
#                                     Script mode Chrome extension folder
#   SHA256SUMS.txt
set -euo pipefail
ROOT="${0:A:h:h}"
APP="$ROOT/dist/Arena Bot.app"
[[ -d "$APP" ]] || { echo "build the app first: release/build_app.sh" >&2; exit 1; }
codesign --verify --deep --strict "$APP"
VERSION="${1:-$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist")}"
OUT="$ROOT/dist/release"
NAME="Arena-Bot-$VERSION-macOS"
mkdir -p "$OUT"
rm -f "$OUT/$NAME.zip" "$OUT/$NAME.dmg" "$OUT/SHA256SUMS.txt"

echo "==> $NAME.zip"
nice -n 20 ditto -c -k --sequesterRsrc --keepParent "$APP" "$OUT/$NAME.zip"

echo "==> $NAME.dmg"
STAGE="$(mktemp -d)"
ditto "$APP" "$STAGE/Arena Bot.app"
ln -s /Applications "$STAGE/Applications"
EXT="$APP/Contents/Resources/app/arena_bot/direct/extension"     # Script mode's Chrome extension (load unpacked)
[[ -d "$EXT" ]] && ditto "$EXT" "$STAGE/Chrome Extension"
nice -n 20 hdiutil create -quiet -volname "Arena Bot $VERSION" -srcfolder "$STAGE" -fs HFS+ \
  -format UDZO -imagekey zlib-level=9 -ov "$OUT/$NAME.dmg"
rm -rf "$STAGE"

echo "==> verifying the zip round-trip"
CHECK="$(mktemp -d)"
ditto -x -k "$OUT/$NAME.zip" "$CHECK"
codesign --verify --deep --strict "$CHECK/Arena Bot.app"
"$CHECK/Arena Bot.app/Contents/MacOS/ArenaBot" --version
rm -rf "$CHECK"

( cd "$OUT" && shasum -a 256 "$NAME.zip" "$NAME.dmg" > SHA256SUMS.txt && cat SHA256SUMS.txt )
ls -lh "$OUT"
