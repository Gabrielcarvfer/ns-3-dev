#!/usr/bin/env bash
# Build VK_LAYER_FORCE_fullDrawIndexUint32 in place.
#
# Needs Vulkan headers: either the distro package (libvulkan-dev, which ships
# vulkan.h + vk_layer.h) or a checkout of KhronosGroup/Vulkan-Headers passed as
# VULKAN_HEADERS=/path/to/Vulkan-Headers/include.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
out="$here/libVkLayer_force_fullDrawIndexUint32.so"

inc=()
if [ -n "${VULKAN_HEADERS:-}" ]; then
    inc=(-I"$VULKAN_HEADERS")
elif [ ! -f /usr/include/vulkan/vk_layer.h ]; then
    echo "error: vk_layer.h not found. Install libvulkan-dev, or set" >&2
    echo "       VULKAN_HEADERS=<Vulkan-Headers>/include" >&2
    exit 1
fi

gcc -O2 -fPIC -shared -fvisibility=hidden \
    "${inc[@]+"${inc[@]}"}" \
    -o "$out" "$here/layer.c"

echo "built $out"
