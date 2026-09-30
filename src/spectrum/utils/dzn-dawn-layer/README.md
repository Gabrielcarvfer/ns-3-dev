# Reaching a real GPU from WSL2 (Mesa Dozen + Dawn)

This is a developer aid for running the spectrum module's WebGPU back-end
(`NS3_WEBGPU=ON`) on a GPU from inside WSL2. It is not needed on Linux,
macOS or Windows, where the WebGPU implementation reaches the device
directly.

## The problem

WSL2 ships no native Vulkan driver for the GPU. The only GPU path is Mesa
**Dozen** (`dzn`), which translates Vulkan to D3D12. Dawn's Vulkan backend
requires the `fullDrawIndexUint32` physical-device feature, and Dozen
reports it false for every real device; only the `llvmpipe` software
rasterizer reports it true. Dawn therefore rejects the GPU and either
falls back to llvmpipe, so that a run believed to be on the GPU silently
measures the CPU, or reports that no adapter is available:

    Warning: Vulkan fullDrawIndexUint32 feature required.
     - While initializing adapter (backend=BackendType::Vulkan)
    [three-gpp-channel-model-wgpu] WebGPU adapter: Null backend

Dawn's Linux prebuilt has no D3D12 backend, and its OpenGL backends need
an application-provided context, so Vulkan through Dozen is the only
option.

## The workaround

`layer.c` is a small Vulkan layer, `VK_LAYER_FORCE_fullDrawIndexUint32`,
that reports the feature as present to the application and strips it back
out when the device is created, which Dozen would otherwise refuse:

1. `vkGetPhysicalDeviceFeatures`/`Features2` report
   `fullDrawIndexUint32 = VK_TRUE`, so Dawn's adapter check passes;
2. `vkGetPhysicalDeviceProperties`/`Properties2` report
   `maxDrawIndexedIndexValue = 0xFFFFFFFF`, which Dawn cross-checks;
3. `vkCreateDevice` clears the bit again on both the `pEnabledFeatures`
   and the chained `VkPhysicalDeviceFeatures2` paths.

This is sound only because the channel model is compute-only: it never
issues an indexed draw, so the feature it claims is never exercised. **Do
not treat this as a general fix for running graphics workloads on Dozen.**

It needs no administrator rights, no Mesa rebuild, and no change to ns-3
or to Dawn.

## Build

    ./build.sh      # needs libvulkan-dev, or VULKAN_HEADERS=<Vulkan-Headers>/include

This writes `libVkLayer_force_fullDrawIndexUint32.so` next to the manifest.

## Use

    export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/dzn_icd.json
    export VK_LAYER_PATH=$PWD/src/spectrum/utils/dzn-dawn-layer
    export VK_INSTANCE_LAYERS=VK_LAYER_FORCE_fullDrawIndexUint32
    export MESA_VK_DEVICE_SELECT=10de:28b8   # the GPU, as vendor:device
    export SLS_BACKEND=Vulkan

`VK_DRIVER_FILES` restricted to Dozen keeps llvmpipe from being chosen
silently, and `MESA_VK_DEVICE_SELECT` picks between several GPUs; read the
identifiers from `vulkaninfo --summary`.

## Always check which device was selected

The back-end prints the adapter it opened. Confirm it names the intended
device before trusting any measurement:

    [three-gpp-channel-model-wgpu] WebGPU adapter: nvidia Microsoft Direct3D12
    (NVIDIA RTX 2000 Ada Generation Laptop GPU) (Dozen: Mesa 26.1.6,
    backend Vulkan, type 1, vendor 0x10de device 0x28b8)

A line naming `llvmpipe` or `Null backend` means the run never reached the
GPU.
