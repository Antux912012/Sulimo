# Phase 3: Lazy Vulkan Mesa ANV (Anti-LLC-Snoop) & `sulimo-opt`

## Obiettivo della Fase
Implementare l'accelerazione GPU **Vulkan Compute** (caricata dinamicamente solo su iGPU Intel Gen 11–12 idonee, evitando *LLC Snoop Storm* tra P-Core e Iris Xe) e completare **`sulimo-opt`** sfruttando le primitive native di **EXT4** e **BTRFS** e il padding **Anti-4K-Aliasing**.

## Agenti Coinvolti
- `VULKAN-ANV` (`dlopen` Vulkan loader, buffer UMA `WC` anti-LLC-snoop, shader SPIR-V allineati a `sulimo-abi.h`)
- `QA-BENCH` (Tool `sulimo-opt` con reflink BTRFS, `fallocate` EXT4, anti-4K-aliasing nibble-split e `imatrix`)
- `ARCH-VALA` (Integrazione `Sulimo.VulkanBackend`)

## Deliverable Specifici (Task List per Antigravity)
1. **Lazy Vulkan Loader & Anti-LLC-Snoop Context (`Sulimo.VkContext`)**:
   - `libvulkan.so.1` aperta via `dlopen()` solo se l'HAL conferma Intel 8th–12th Gen con `VK_KHR_shader_integer_dot_product` e `VK_KHR_16bit_storage`.
   - Allocazione buffer pesi GPU su memoria `DEVICE_LOCAL` Write-Combining (`WC` / non-cached lato CPU) durante l'esecuzione shader per evitare che la iGPU Iris Xe invalidi la cache L3 dei P-Core (*LLC Snoop Storm*).
2. **Compute Shaders GLSL -> SPIR-V**:
   - Shader `matmul_q4_k.comp`, `matmul_q8_0.comp`, `rmsnorm.comp`, `rope.comp` e `flash_attn_decode.comp` con `push_constant` verificate rispetto a `sulimo-abi.h` e subgroup size 16/32 di Mesa `ANV`.
3. **Ottimizzatore Modelli `sulimo-opt` (EXT4, BTRFS & Anti-4K-Aliasing)**:
   - `sulimo-opt repack --target haswell-avx2 input.gguf output.sulimo.gguf`:
     - **Su BTRFS**: Clona header e tensori invariati tramite **`ioctl(FICLONERANGE)`** (zero spazio disco aggiuntivo, zero scritture NAND) e imposta `FS_NOCOMP_FL`.
     - **Su EXT4**: Pre-alloca il file destinazione con **`fallocate()`** per extent fisici contigui.
     - Trasforma i tensori nel layout **Colibrì Nibble-Interleaved Split** con **64-byte Anti-4K-Aliasing Padding** e allineamento `STATX_DIOALIGN` per `O_DIRECT`.
   - `sulimo-opt quantize --imatrix calib.dat --type Q4_K_M`: quantizzazione calibrata per preservare l'accuratezza su modelli compatti.

## Criteri di Accettazione (Definition of Done)
- Su BTRFS, `sulimo-opt repack` completa l'ottimizzazione di un modello da 4 GB in < 1.5 secondi usando una frazione minima dello spazio disco grazie ai reflink.
- Incremento **+35% / +60% tok/s** su Intel Iris Xe (11th/12th Gen) rispetto alla CPU, e zero overhead di caricamento driver su Intel 4th–7th Gen.
