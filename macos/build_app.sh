#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_NAME="Anvil"
EXECUTABLE_NAME="AnvilApp"
CLI_NAME="anvil"
BUNDLE_ID="com.anvil.app"
VERSION="0.0.1"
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
            echo "  --install   Copy Anvil.app to ~/Applications/ and link ~/.local/bin/anvil"
            echo "  --system    Copy Anvil.app to /Applications/ and link /usr/local/bin/anvil"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

cd "$SCRIPT_DIR"

echo "==> Building ${EXECUTABLE_NAME} and ${CLI_NAME} (release, arm64)..."
# Pass the SDK to the Clang link step as well as Swift. Otherwise Swift Build can
# record the deployment target as the SDK and AppKit uses the older appearance.
swift build -c release --arch arm64 \
    -Xswiftc -Xclang-linker -Xswiftc "-isysroot$(xcrun --sdk macosx --show-sdk-path)"

BIN_DIR="$(swift build -c release --arch arm64 --show-bin-path)"
APP_BIN_PATH="${BIN_DIR}/${EXECUTABLE_NAME}"
CLI_BIN_PATH="${BIN_DIR}/${CLI_NAME}"

if [[ ! -x "$APP_BIN_PATH" ]]; then
    echo "Error: expected executable at ${APP_BIN_PATH}" >&2
    exit 1
fi
if [[ ! -x "$CLI_BIN_PATH" ]]; then
    echo "Error: expected CLI binary at ${CLI_BIN_PATH}" >&2
    exit 1
fi

DIST_DIR="${SCRIPT_DIR}/dist"
APP_BUNDLE="${DIST_DIR}/${APP_NAME}.app"
CONTENTS_DIR="${APP_BUNDLE}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"

rm -rf "$APP_BUNDLE" "${DIST_DIR}/${CLI_NAME}"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

echo "==> Copying release binaries..."
cp "$APP_BIN_PATH" "${MACOS_DIR}/${EXECUTABLE_NAME}"
chmod +x "${MACOS_DIR}/${EXECUTABLE_NAME}"
cp "$CLI_BIN_PATH" "${MACOS_DIR}/${CLI_NAME}"
chmod +x "${MACOS_DIR}/${CLI_NAME}"
cp "$CLI_BIN_PATH" "${DIST_DIR}/${CLI_NAME}"
chmod +x "${DIST_DIR}/${CLI_NAME}"

echo "==> Copying Metal shader sources..."
SHADERS_DIR="${RESOURCES_DIR}/Shaders"
mkdir -p "$SHADERS_DIR"
for shader_src in "${SCRIPT_DIR}"/Sources/CAnvil*/Shaders/*.metal; do
    if [[ -f "$shader_src" ]]; then
        cp "$shader_src" "${SHADERS_DIR}/$(basename "$shader_src")"
    fi
done
if [[ -f "${SCRIPT_DIR}/Resources/pi-anvil.mjs" ]]; then
    cp "${SCRIPT_DIR}/Resources/pi-anvil.mjs" "${RESOURCES_DIR}/pi-anvil.mjs"
fi
for res_bundle in "${BIN_DIR}"/Anvil_*.bundle; do
    if [[ -d "$res_bundle" ]]; then
        ditto "$res_bundle" "${RESOURCES_DIR}/$(basename "$res_bundle")"
    fi
done

echo "==> Generating AppIcon.icns from pure vector CoreGraphics..."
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
echo "==> Signing ${APP_BUNDLE} and ${DIST_DIR}/${CLI_NAME} with identity '${IDENTITY}'..."
/usr/bin/codesign --force --sign "$IDENTITY" "${DIST_DIR}/${CLI_NAME}"
/usr/bin/codesign --force --sign "$IDENTITY" "${MACOS_DIR}/${CLI_NAME}"
/usr/bin/codesign --force --deep --sign "$IDENTITY" "$APP_BUNDLE"
/usr/bin/codesign --verify --deep --strict "$APP_BUNDLE"
/usr/bin/codesign --verify --strict "${DIST_DIR}/${CLI_NAME}"

echo "==> Built ${APP_BUNDLE} and ${DIST_DIR}/${CLI_NAME}"

if [[ "$INSTALL_SYSTEM" -eq 1 ]]; then
    rm -rf "/Applications/${APP_NAME}.app"
    ditto "$APP_BUNDLE" "/Applications/${APP_NAME}.app"
    echo "==> Installed to /Applications/${APP_NAME}.app"
    if [[ -d "/usr/local/bin" && -w "/usr/local/bin" ]]; then
        ln -sf "/Applications/${APP_NAME}.app/Contents/MacOS/${CLI_NAME}" "/usr/local/bin/${CLI_NAME}"
        echo "==> Linked /usr/local/bin/${CLI_NAME}"
    else
        echo "==> Note: /usr/local/bin is not writable; run:"
        echo "    sudo ln -sf /Applications/${APP_NAME}.app/Contents/MacOS/${CLI_NAME} /usr/local/bin/${CLI_NAME}"
    fi
elif [[ "$INSTALL_USER" -eq 1 ]]; then
    USER_APPS="${HOME}/Applications"
    mkdir -p "$USER_APPS"
    rm -rf "${USER_APPS}/${APP_NAME}.app"
    ditto "$APP_BUNDLE" "${USER_APPS}/${APP_NAME}.app"
    echo "==> Installed to ${USER_APPS}/${APP_NAME}.app"
    USER_BIN="${HOME}/.local/bin"
    mkdir -p "$USER_BIN"
    ln -sf "${USER_APPS}/${APP_NAME}.app/Contents/MacOS/${CLI_NAME}" "${USER_BIN}/${CLI_NAME}"
    echo "==> Linked ${USER_BIN}/${CLI_NAME}"
fi
