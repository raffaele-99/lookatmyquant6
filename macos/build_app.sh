#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_NAME="LookAtMyQuant-6"
EXECUTABLE_NAME="LookAtMyQuantApp"
BUNDLE_ID="com.lookatmyquant.app"
VERSION="0.7.0"
BUILD_NUMBER="1"

INSTALL_USER=0
INSTALL_SYSTEM=0

for arg in "$@"; do
    case "$arg" in
        --install)
            INSTALL_USER=1
            ;;
        --system)
            INSTALL_SYSTEM=1
            ;;
        -h|--help)
            echo "Usage: $(basename "$0") [--install] [--system]"
            echo "  --install   Copy LookAtMyQuant-6.app to ~/Applications/"
            echo "  --system    Copy LookAtMyQuant-6.app to /Applications/"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

cd "$SCRIPT_DIR"

echo "==> Building ${EXECUTABLE_NAME} (release, arm64)..."
swift build -c release --arch arm64

BIN_DIR="$(swift build -c release --arch arm64 --show-bin-path)"
BIN_PATH="${BIN_DIR}/${EXECUTABLE_NAME}"
if [[ ! -x "$BIN_PATH" ]]; then
    echo "Error: expected executable at ${BIN_PATH}" >&2
    exit 1
fi

DIST_DIR="${SCRIPT_DIR}/dist"
APP_BUNDLE="${DIST_DIR}/${APP_NAME}.app"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"

rm -rf "$APP_BUNDLE"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

echo "==> Copying release binary..."
cp "$BIN_PATH" "${MACOS_DIR}/${EXECUTABLE_NAME}"
chmod +x "${MACOS_DIR}/${EXECUTABLE_NAME}"

echo "==> Generating geometric AppIcon.icns..."
TMP_ICON_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_ICON_DIR"' EXIT
ICONSET_DIR="${TMP_ICON_DIR}/AppIcon.iconset"
swift "${SCRIPT_DIR}/Resources/generate_icon.swift" "$ICONSET_DIR"
/usr/bin/iconutil -c icns "$ICONSET_DIR" -o "${RESOURCES_DIR}/AppIcon.icns"

echo "==> Writing Info.plist..."
cat > "${CONTENTS_DIR}/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>${APP_NAME}</string>
    <key>CFBundleExecutable</key>
    <string>${EXECUTABLE_NAME}</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>${VERSION}</string>
    <key>CFBundleVersion</key>
    <string>${BUILD_NUMBER}</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.developer-tools</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
    </dict>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
</dict>
</plist>
EOF

echo -n "APPL????" > "${CONTENTS_DIR}/PkgInfo"

IDENTITY="${CODESIGN_IDENTITY:--}"
echo "==> Signing ${APP_BUNDLE} with identity '${IDENTITY}'..."
/usr/bin/codesign --force --deep --sign "$IDENTITY" "$APP_BUNDLE"
/usr/bin/codesign --verify --deep --strict "$APP_BUNDLE"

echo "==> Built ${APP_BUNDLE}"

if [[ "$INSTALL_SYSTEM" -eq 1 ]]; then
    rm -rf "/Applications/${APP_NAME}.app"
    ditto "$APP_BUNDLE" "/Applications/${APP_NAME}.app"
    echo "==> Installed to /Applications/${APP_NAME}.app"
elif [[ "$INSTALL_USER" -eq 1 ]]; then
    USER_APPS="${HOME}/Applications"
    mkdir -p "$USER_APPS"
    rm -rf "${USER_APPS}/${APP_NAME}.app"
    ditto "$APP_BUNDLE" "${USER_APPS}/${APP_NAME}.app"
    echo "==> Installed to ${USER_APPS}/${APP_NAME}.app"
fi
