# SPIR-V/NIR inventory for a future panthor compute shim

Status: **research only, 2026-12-19**. No shader or runtime ABI was changed.

This note records the first pass on the question raised alongside the Vulkan
zero-copy fix: if we want a Metal-shaped userspace driver that talks to
`panthor` directly instead of going through panvk, what is the realistic path
from our existing shader sources to Mali-G720 hardware commands?

## Local Vulkan shader inventory

`backends/vulkan/shaders/` contains 67 `.glsl` sources and 67 matching `.spv`
modules (63 at the top level; the rest in explicit-integer-dot subdirectories).
The top-level modules were disassembled with `spirv-dis` and validated with
`spirv-val --target-env vulkan1.3`:

- **63/63 valid** for Vulkan 1.3 target.
- Every module declares only `OpCapability Shader`; no subgroup, cooperative
  matrix, int64/atomic, 16-bit-float or BF16 capabilities are used.
- Scalar types are uniform: `OpTypeInt 32 0`, `OpTypeInt 32 1`,
  `OpTypeFloat 32` (one of each per module). This is an F32/int32 compute set.
- Workgroup sizes: `LocalSize 256 1 1` (47 modules) and `LocalSize 16 16 1`
  (16 modules).
- GLSL.std.450 extended instructions are narrow: `Fma` 124, `Exp` 31,
  `FAbs` 16, `InverseSqrt` 5, `Sqrt` 3, `Log` 1.
- Dominant ops are ordinary loads/stores/access chains, integer loop control,
  and F32 add/mul/sub. There are no texture, image, geometry or barrier-heavy
  shaders in this set.

`glslangValidator` is **not installed** on this host, but `spirv-dis` and
`spirv-val` are. The repository already has an offline shader rebuild/identity
checker (`scripts/check-vulkan-shaders.ts`) that treats generator-word
normalisation and validation as gates; that remains the source of truth for
shader identity.

**Implication:** the current kernels are a favourable starting point for a
custom panthor compute backend. We do not need to emulate subgroups, matrix
units, BF16 or exotic memory ops to port them; the hard part is ABI and ISA
lowering, not shader-language breadth.

## Mesa/NIR lowering path (upstream source, verified via GitLab API)

Relevant upstream directories (Mesa `main` at the time of checking):

- `src/compiler/spirv/` — SPIR-V → NIR (`spirv_to_nir`, `nir_options`).
- `src/compiler/nir/` — generic NIR and optimisation/lower passes.
- `src/panfrost/compiler/pan_nir.h` and `pan_nir_*.c` — Panfrost-specific NIR
  lowering (global/base memory, subgroups, trig, sysvals, I/O).
- `src/panfrost/compiler/bifrost/bifrost_nir.c` — Bifrost/Valhall NIR entry.
- `src/panfrost/compiler/bifrost/bifrost_compile.c` — compiler driver.
- `src/panfrost/compiler/bifrost/valhall/va_lower_isel.c`, `va_pack.c`,
  `ISA.xml`, `valhall.py` — Valhall instruction selection, scheduling, packing
  and ISA definitions.
- `src/panfrost/vulkan/csf/panvk_vX_cmd_dispatch.c`,
  `panvk_vX_instr.c`, `panvk_vX_gpu_queue.c` — panvk's CSF command-stream and
  submit path (a reference for a compute-only shim). Upstream also has
  `valhall/` and `fifthgen/` trees under `src/panfrost/vulkan`; the latter was
  skeletal at check time, so exact G720 coverage must be verified against the
  installed Mesa 26.1.6 branch rather than assumed.

The host exposes `/usr/include/drm/panthor_drm.h`, and `panthor`, `drm_gpuvm`
and `gpu_sched` are loaded. The uAPI has `DEV_QUERY`, `VM_CREATE/BIND`,
`BO_CREATE`, `BO_MMAP_OFFSET`, `GROUP_CREATE/SUBMIT`, tiler heaps and a
userspace-mapped flush-id MMIO page. That is enough surface for a compute-only
driver: buffers and command submission go through ioctls; the kernel retains
scheduling, paging and reset ownership. A shim must **not** be sold as bypassing
the kernel driver.

## What a minimal shim would need

1. **Single-kernel ABI first.** Copy the descriptor/push-constant layout of one
   existing wrapper (e.g. `VkLinearF32` or `VkRMSNormF32`) and freeze it. The
   Vulkan descriptor set and push data are part of the contract; a shim that
   only accepts SPIR-V but reinterprets bindings is not compatible.
2. **SPIR-V → NIR using Mesa code, not an MSL frontend.** MSL compilation is not
   available here (`SPIRV-Cross` translates in the other direction), and
   Apple's compiler is irrelevant to Mali. Reuse `spirv_to_nir` with
   panfrost NIR options, then the existing panfrost/bifrost/valhall lowering.
3. **Compute-only command stream.** Generate CSF dispatch instructions for one
   workgroup size, submit via `DRM_PANTHOR_GROUP_SUBMIT`, and synchronise with
   DRM syncobjs/timelines. Skip tiler heaps, textures and graphics state.
4. **Own the cache protocol.** panvk exposes `DEVICE_LOCAL|HOST_VISIBLE|
   HOST_COHERENT` but not `HOST_CACHED`; the newly added opt-in
   (`GO_PHERENCE_VULKAN_ALLOW_UNCACHED_HOST=1`) admits those mappings for
   Vulkan CPU borrow. A shim would map panthor BOs directly and must issue the
   right cache-flush instructions and flush-id reduction itself.
5. **Parity gate.** Reuse the repository's independent numerical fixtures and
   CPU SIMD oracle. The 63-module validation result only proves SPIR-V
   well-formedness, not numerical equivalence after Valhall lowering.

## Next concrete experiments (not yet done)

- Add a small checker that records per-module capability/op histograms and
  `spirv-val` status into a report, so shader drift is visible.
- Build a standalone `spirv_to_nir` probe against Mesa source for one small
  kernel (`rms_norm_f32.spv`) with panfrost `nir_options`; dump NIR and list any
  unsupported op or intrinsic.
- Cross-compile that NIR through `bifrost_compile`/Valhall ISA and disassemble
  the result; compare register pressure and instruction count with the GLSL
  source's obvious loop structure.
- Only then design the Go-side shim API (device/buffer/pipeline/queue/fence)
  and implement one end-to-end RMSNorm parity test.

## Bottom line

The shader set is simple enough that SPIR-V → NIR → Valhall is a credible
first step. The unknown is not shader expressiveness but the cost of owning a
buffer/synchronisation/command-stream ABI and proving numerical parity on a
non-conformant vendor kernel. Keep this as a research track; do not make it a
default backend until one kernel passes an independent fixture on this host.
