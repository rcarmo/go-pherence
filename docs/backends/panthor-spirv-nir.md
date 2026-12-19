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

## Permanent ABI probe (2026-12-19)

The one-off `spirv-dis` text probe is now a regular Go test. The parser lives
in `internal/spirvabi`, and `backends/vulkan/vulkan_abi_test.go` applies it to
the checked-in `.spv` binaries (no external tool, no Vulkan device) and
compares a structured summary against
`backends/vulkan/testdata/vulkan-abi-summary.json`. Run it with
`go test ./backends/vulkan -run '^TestVulkanShaderABISummary$'`; regenerate the
fixture deliberately with `GO_PHERENCE_UPDATE_VULKAN_ABI_GOLDEN=1` after an
authorised shader change. It runs as part of the normal `go test ./...` and
`make host-test` gates. The test also enforces the current shape invariants
(local size, <=40-byte push constants, set 0, 1-8 bindings, <=27,200 bytes of
workgroup memory, and the workgroup/barrier pairing). A targeted profile run of
the parser tests showed no material CPU samples and about 150 KB total
allocation, dominated by the testing harness and the per-module declaration
maps in `Parse`; no optimisation was justified at this size. Raw profiles were
discarded after analysis.

Results captured by the golden file:

- **All 63 modules have descriptor bindings**, always `set=0`, with 2–8 bindings
  per kernel (`StorageBuffer` or `Uniform`); binding names come from the buffer
  block struct, e.g. `X:x`, `W:weight`, `Out:out_data`.
- **Push-constant sizes are small**: 4, 8, 12, 16, 20, 24, 28, 36 or 40 bytes
  (max 40). A shim's push ABI can be a fixed <=40-byte blob.
- **Two workgroup geometries only**: `256×1×1` (47 modules) and `16×16×1`
  (16 modules). A shim can start with just these two dispatch shapes.
- **24 modules use workgroup memory**, from 1,024 up to 27,200 bytes; 39 use
  none. All 24 also contain `OpControlBarrier` (2, 3, 5, 6 or 8 barriers).
  These are the reduction/attention kernels that need careful shared-memory and
  barrier emission; the other 39 are simpler.
- **53 distinct full ABI shapes** exist across the 63 modules, so a generic
  descriptor parser is not worthwhile for a first shim: freeze one kernel's
  binding/push layout first, as previously proposed.
- A conservative `spirv-opt --ccp --eliminate-dead-branches
  --eliminate-dead-code-aggressive --merge-blocks --simplify-instructions` pass
  on `rms_norm_f32.spv` kept the module valid for `vulkan1.3` and removed only
  10 structural ops (210 → 200), mostly labels/branches. This suggests the
  stored modules are already close to a minimal form; a shim's SPIR-V frontend
  will see the loop/reduction structure essentially as written in GLSL.

A standalone Mesa build was attempted and **stopped** before completion on
user instruction; no Mesa source, build directory or object files were kept.
The NIR/Valhall compile path below therefore remains untested here.

## Remaining concrete experiments

- Build a standalone `spirv_to_nir` probe against Mesa source for one small
  kernel (`rms_norm_f32.spv`) with panfrost `nir_options`; dump NIR and list any
  unsupported op or intrinsic. Do this in a disk-backed build tree, not `/tmp`.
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
