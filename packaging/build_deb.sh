#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

VERSION=$(grep -m1 "version:" "${ROOT_DIR}/meson.build" | sed -E "s/.*'([^']+)'.*/\1/")
BUILD_DIR="${ROOT_DIR}/build-deb"
STAGE_DIR="${ROOT_DIR}/build-deb-stage"

echo "==> Building Sulimo Engine & Valinor App v${VERSION} (Meson + LTO)..."
rm -rf "${BUILD_DIR}" "${STAGE_DIR}"
meson setup "${BUILD_DIR}" --prefix=/usr --buildtype=release -Denable_tests=false
ninja -C "${BUILD_DIR}"
DESTDIR="${STAGE_DIR}" ninja -C "${BUILD_DIR}" install

mkdir -p "${STAGE_DIR}/DEBIAN" \
         "${STAGE_DIR}/usr/share/icons/hicolor/512x512/apps" \
         "${STAGE_DIR}/usr/share/icons/hicolor/scalable/apps" \
         "${STAGE_DIR}/usr/share/metainfo" \
         "${STAGE_DIR}/usr/share/doc/sulimo-valinor"

chmod 755 "${STAGE_DIR}/DEBIAN"

# Install icons and metainfo (Sulimo SVG + Valinor 512x512 PNG)
if [ -f "${ROOT_DIR}/data/icons/hicolor/scalable/apps/io.github.antux912012.Sulimo.svg" ]; then
  install -m 644 "${ROOT_DIR}/data/icons/hicolor/scalable/apps/io.github.antux912012.Sulimo.svg" \
    "${STAGE_DIR}/usr/share/icons/hicolor/scalable/apps/io.github.antux912012.Sulimo.svg"
fi

if [ -f "${ROOT_DIR}/data/icons/hicolor/512x512/apps/io.github.antux912012.Valinor.png" ]; then
  install -m 644 "${ROOT_DIR}/data/icons/hicolor/512x512/apps/io.github.antux912012.Valinor.png" \
    "${STAGE_DIR}/usr/share/icons/hicolor/512x512/apps/io.github.antux912012.Valinor.png"
fi

if [ -f "${ROOT_DIR}/data/io.github.antux912012.Valinor.metainfo.xml" ]; then
  install -m 644 "${ROOT_DIR}/data/io.github.antux912012.Valinor.metainfo.xml" \
    "${STAGE_DIR}/usr/share/metainfo/io.github.antux912012.Valinor.metainfo.xml"
fi

install -m 644 "${ROOT_DIR}/00_MASTER_ARCHITECTURE.md" \
  "${STAGE_DIR}/usr/share/doc/sulimo-valinor/MASTER_ARCHITECTURE.md"

cat <<EOF > "${STAGE_DIR}/DEBIAN/control"
Package: sulimo-valinor
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: amd64
Depends: libc6, libglib2.0-0t64 | libglib2.0-0, libgtk-4-1, libadwaita-1-0
Recommends: mesa-vulkan-drivers
Provides: sulimo, valinor, sulimo-opt
Maintainer: Antonio <antux912012@users.noreply.github.com>
Homepage: https://github.com/Antux912012/Sulimo
Description: Sulimo Inference Engine & Valinor Multi-Backend Desktop App
 Pure Vala + C11 + GTK4/Libadwaita local LLM inference engine (Sulimo) and
 lightweight multi-engine desktop hub (Valinor) with Nord UI, Intel 4th-12th Gen
 AVX2/AVX-VNNI SIMD kernels, DDR4 UDIMM/SODIMM topology tuning, EXT4/BTRFS
 Hybrid Pin+Stream storage, lazy Vulkan ANV compute, and SPSC Watchdog IPC.
EOF

DEB_PATH="${ROOT_DIR}/sulimo-valinor_${VERSION}_amd64.deb"
dpkg-deb --build --root-owner-group "${STAGE_DIR}" "${DEB_PATH}"
rm -rf "${BUILD_DIR}" "${STAGE_DIR}"
echo "==> Built ${DEB_PATH}"
