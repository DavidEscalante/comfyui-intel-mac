#!/bin/zsh
# Build the Mac apps into /Applications/Claude Apps:
#   build.sh                     both apps
#   build.sh webui|comfyui       one of them
#   build.sh <which> <folder>    somewhere else (<which> may be "all")
# Needs the Swift compiler from Xcode or the Command Line Tools.
# "Stable Diffusion.app" runs ~/stable-diffusion-webui/run.sh, "ComfyUI.app" runs ~/ComfyUI/run.sh.
set -eu
HERE=${0:A:h}
WHICH=${1:-all}
DEST=${2:-"/Applications/Claude Apps"}
case $WHICH in
  all) KINDS=(webui comfyui) ;;
  webui|comfyui) KINDS=($WHICH) ;;
  *) echo "usage: build.sh [all|webui|comfyui] [folder]" >&2; exit 2 ;;
esac

WORK=$(mktemp -d)
/usr/bin/xcrun swiftc -O -swift-version 5 "$HERE/main.swift" -o "$WORK/launcher"

for KIND in $KINDS; do
  if [[ $KIND == comfyui ]]; then
    NAME="ComfyUI"; EXE=comfyui; ID=io.github.davidescalante.comfyui
  else
    NAME="Stable Diffusion"; EXE=stable-diffusion; ID=io.github.davidescalante.stable-diffusion-webui
  fi
  APP="$WORK/$NAME.app"
  mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
  cp "$WORK/launcher" "$APP/Contents/MacOS/$EXE"
  /usr/bin/xcrun swift "$HERE/icon.swift" "$WORK/$KIND.iconset" $KIND
  iconutil -c icns "$WORK/$KIND.iconset" -o "$APP/Contents/Resources/AppIcon.icns"
  cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>$NAME</string>
  <key>CFBundleDisplayName</key><string>$NAME</string>
  <key>CFBundleIdentifier</key><string>$ID</string>
  <key>CFBundleExecutable</key><string>$EXE</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
  <key>AppKind</key><string>$KIND</string>
</dict></plist>
PLIST
  codesign --force -s - "$APP"
  mkdir -p "$DEST"
  # ${..:?} makes the script stop instead of removing anything if a name were ever empty.
  rm -rf "${DEST:?}/${NAME:?}.app"
  mv "$APP" "$DEST/"
  echo "Built $DEST/$NAME.app"
done
rm -rf "${WORK:?}"
