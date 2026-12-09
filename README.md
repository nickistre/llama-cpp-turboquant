# llama.cpp (TurboQuant fork)

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++ with aggressive KV cache and weight quantization</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)

A fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (upstream). This tree adds the **TurboQuant** feature set on top of an upstream base: upstream changes are cherry-picked on an ongoing basis where they add benefit, rather than being merged wholesale.

[manifesto](https://github.com/ggml-org/llama.cpp/discussions/205) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## About this branch

`main-custom` combines the following on top of upstream `ggml-org/llama.cpp`,
to serve as the standard build for internal deployments (`home-kubernetes/llamacpp`,
`llamacpp-amd`). Each item after the base is a separate branch off the TurboQuant base
`f7c3638e8`, merged here with a merge commit. Each item lists its branch, the commits
that make it up, and the upstream PR, issue or discussion it came from.
`git log --first-parent f7c3638e8..` lists the merges, and `git log --no-merges f7c3638e8..`
lists every commit this branch adds to the TurboQuant base.
`main-upstream-custom` carries items 2, 3, 5, 6, 8, 9 and 10 re-ported onto current upstream `master`,
without the TurboQuant base; see "About this branch" in its README.

1. **Base: TurboQuant** - [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)
   (`feature/turboquant-kv-cache`, rebased onto `f7c3638e8` on 2026-12-01). Adds the
   turbo2-6 KV-cache quantization types, Vulkan/ROCm support, multimodal `llama-server`, an
   opt-in `--moe-cache` expert cache for CPU-offloaded MoE models (see
   `docs/backend/MOE-CACHE.md`), opt-in block KV streaming (`--kv-stream-arena-mib`) to
   bound VRAM at long context, and the `TQ3_1S`/`TQ4_1S`/`TQ3_4S` WHT-rotated weight types
   (native CUDA/HIP MMQ and dp4a paths; see "About this fork" below).
2. **Auto-save/restore slot state** (`feature/slot-autosave`: `8722cc7a8`, `4933289db`) - adapted from the
   auto-save/restore commit in
   [European-tech's PR #20822](https://github.com/ggml-org/llama.cpp/pull/20822) (open,
   unmerged upstream). Retargeted to call this fork's native checkpoint-sidecar mechanism
   (`checkpoints_save_sidecar`/`checkpoints_load_sidecar`) instead of the PR's own, since
   TurboQuant already has equivalent checkpoint persistence. Saves each slot's KV state +
   context checkpoints to `--slot-save-path` on process exit and restores them on the next
   load of the same model, so a router-mode model hot-swap (or host restart) doesn't force a
   full prompt re-prefill. `4933289db` gates it on slot content (`has_media()`) instead of on
   whether the model has an mmproj, the rule upstream
   [PR #25076](https://github.com/ggml-org/llama.cpp/pull/25076) set for the manual `/slots`
   API. On a multimodal model, text-only slots are saved and image/audio slots are skipped,
   and the state file gets a `-mtmd` suffix. The same commit caps the `.ckpt` sidecar read at
   restore to 8 GiB (`LLAMA_CKPT_SIDECAR_MAX_MIB`, `0` = no cap). Over the cap, the sidecar is
   skipped and restore falls back to the tip checkpoint, which works around a crash restoring
   12+ GiB sidecars.
3. **Prompt cache disk tier** (`--cache-disk N`, MiB, `-1` = no limit; `feature/disk-cache`,
   built on `feature/slot-autosave`: `7cf79867b`, `fee24481f`, `4b924522e`) - entries evicted from
   the `--cache-ram` prompt cache are written to `--slot-save-path` instead of dropped, and the
   whole RAM cache plus every slot is written there on exit or sleep. A returning conversation
   restores from disk instead of re-prefilling, so many concurrent sessions on one `--parallel 1`
   model no longer evict each other. The disk index is rebuilt on startup; when enabled it
   replaces the per-slot auto-save/restore above. Entries holding media are not written. Writes
   happen only on eviction and exit, so a crash loses the entries still in RAM. With
   `--cache-disk-shared` (`fee24481f`), the size limit covers every server using the same `--slot-save-path`
   (e.g. all llama-swap models): the oldest entries of any model are removed first, and entries
   saved with other model files or settings are kept instead of deleted. `4b924522e` fixes an
   abort on the first disk write or lookup on any server started with `--mmproj`. Branch
   feature, nothing upstream; the request it answers is
   [issue #20697](https://github.com/ggml-org/llama.cpp/issues/20697).
4. **Upstream CUDA MMQ fixes** (`backport/cuda-mmq`: `0d30df007`, `79e3f03e7`) - cherry-picked from upstream: "fix MMQ memory fault if
   n_expert >> n_ubatch" ([#29941](https://github.com/ggml-org/llama.cpp/pull/29941)) and "fix MMQ
   out-of-bounds reads" ([#29953](https://github.com/ggml-org/llama.cpp/pull/29953)). #29953 was
   ported by hand, because this branch predates upstream's `prec_src1` plumbing.
5. **Decode-overflow parking** (`--decode-overflow-policy off|newest|largest|least-output`,
   default `off`; `feature/decode-overflow-parking`: `2bffcda05`, `b1c4c3a34`) - ported from the sample commits in
   [ggml-org/llama.cpp discussion #31976](https://github.com/ggml-org/llama.cpp/discussions/31976)
   (proposal only, nothing merged upstream). With `--kv-unified`, a decode that runs out of KV
   cells normally fails every active session with "Context size has been exceeded". With the
   policy set, one session (the newest, the one with the largest KV extent, or the one with the
   least output) is saved to the `--cache-ram` prompt cache and deferred, the others keep
   decoding, and it resumes from the cache when there is room. Its sampler (grammar, reasoning
   budget, RNG) moves with it, and the client sees one uninterrupted response with normal token
   counts and timings. Parked sessions resume ahead of new requests, on any free slot. On a
   multimodal model, text-only sessions park like any other; a session holding image or audio
   tokens is never parked (`b1c4c3a34`; before it, parking never picked a session on an mmproj
   model and aborted the server when it did). `--decode-overflow-reserve N` holds back sessions that would leave N or fewer cells free.
   Requires `--kv-unified` and `--cache-ram`. It turns itself off with a warning for the KV-stream
   arena and for MTP, EAGLE3, DFlash or DSpark drafting. The same commit makes a prompt-cache
   restore that fails for lack of cells clear the idle slots and retry, or wait for a busy slot
   to finish, instead of re-prefilling the whole prompt. Tested on CPU only so far.
6. **Keep the newest checkpoints in an over-limit prompt cache entry** (`fix/prompt-cache-checkpoint-trim`: `1fd118e48`) -
   `server_prompt_cache::alloc()` used to skip a whole entry when its state plus context
   checkpoints exceeded `--cache-ram`, so long sessions on hybrid-recurrent models were never
   cached and re-prefilled after their slot was reused. Now only a state that is over the
   limit on its own is skipped. Otherwise the entry keeps the newest checkpoints that fit
   (log: `keeping the newest N of M checkpoints`). Branch fix, nothing upstream; upstream
   [PR #24649](https://github.com/ggml-org/llama.cpp/pull/24649) (closed unmerged) took the
   opposite approach of dropping checkpoints from cache entries.
7. **Checkpoint memory with a draft model** (`backport/kv-partial-only`: `9ef8cdce4`) - cherry-pick of upstream
   [PR #30514](https://github.com/ggml-org/llama.cpp/pull/30514) "kv-cache: honor PARTIAL_ONLY
   in the plain KV cache" (`e467e5b5e`, which superseded
   [PR #29509](https://github.com/ggml-org/llama.cpp/pull/29509)). Checkpoints are written with
   `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`, but the plain `llama_kv_cache` ignored the flag, so a
   draft context (an MTP head, or a dense `-md` drafter) copied its whole KV into every
   checkpoint. Checkpoints then grew with depth: on Qwen3.8-27B + MTP they reached ~1 GiB each
   at ~200k tokens, and 17-32 of them OOM-killed a 31 GB host. The plain cache now writes
   nothing for `PARTIAL_ONLY` unless it is SWA, and the hybrid and iSWA wrappers delegate to
   it. Conflicts with the fork: `llama-memory-hybrid-idx.cpp` keeps its own indexer gate, the
   upstream try/catch in `llama_memory_hybrid::state_read` was left out (`state_clear()` is not
   in this branch), and `llama-kv-cache-dsa-iswa.cpp` doesn't exist here. **Compatibility:**
   a checkpoint saved by an earlier build with a draft model (`.pcache-*` disk-tier entries,
   `.ckpt` sidecars) holds the full draft KV, and this build aborts on it with `checkpoint
   size mismatch`. Delete those files for draft-model servers when upgrading. Not yet
   backported: upstream [PR #30137](https://github.com/ggml-org/llama.cpp/pull/30137), which
   shares checkpoints between the slot and the prompt cache by reference instead of copying
   them. It conflicts with every branch feature that handles `server_prompt::checkpoints`
   (items 2, 3, 5, 6).
8. **Over-limit prompt cache entries go straight to disk** (`feature/prompt-cache-disk-stream`:
   `e6be6268a`) - with `--cache-disk` on, a slot state larger than the whole `--cache-ram` limit
   used to be skipped (log: `exceeds cache size limit ..., skipping`), so a long session (e.g. a
   2.2 GiB state at ~140k tokens against `--cache-ram 2048`) was lost when its slot was reused.
   Now it is written to the disk tier (log: `..., writing it to disk`) through a new fork-only API,
   `llama_state_seq_write_fp()`, which streams the sequence state to a `FILE *` one tensor chunk at
   a time, so the state is never copied whole into host RAM. Disk restore streams back the same way
   (`llama_state_seq_read_fp()`); before, every disk restore allocated the full state in RAM. The
   `.pcache-*` file format does not change. Without `--cache-disk` the entry is still skipped.
   Tested on CPU only so far.
   Branch feature, nothing upstream. The same change is on `main-upstream-custom` as
   `feature/prompt-cache-disk-stream-up`.
9. **Minimum checkpoints before the disk tier takes an entry** (`--cache-ram-min-checkpoints N`,
   default `1`; `feature/prompt-cache-min-checkpoints`: `3ba96749d`, `826f9eac0`) - item 6 keeps an entry in RAM
   by dropping its oldest checkpoints, down to none (log: `keeping the newest 0 of 3 checkpoints`).
   A recurrent or SWA state without a checkpoint can only be extended, so re-sending the same or a
   shorter prompt re-processes it from token 0, and the dropped checkpoints are gone for good when
   the entry later moves to disk. With `--cache-disk` on, an entry that would keep fewer than N
   checkpoints (capped at the number it has; `-1` = all) is written whole to the disk tier
   instead (log: `..., writing it to disk with all M checkpoints`). The default `1` only acts when
   an entry would keep none, and models without checkpoints are not affected; `0` restores the
   old trimming. If the disk tier cannot take it (no `--cache-disk`, media tokens, speculative
   checkpoint state, over the `--cache-disk` limit), the entry is trimmed as before. Tested on CPU
   only so far.
   Branch feature, nothing upstream. The same change is on `main-upstream-custom` as
   `feature/prompt-cache-min-checkpoints-up`.
10. **Binary releases built by Gitea Actions** (`feature/ci-binaries`: `f39d73b40`, `6a3d5e395`,
   `64a763f9e`, `768e380f8`) - `.gitea/workflows/binaries.yaml` builds every push to this branch
   for CUDA (sm_75), ROCm (gfx1100) and Vulkan, and publishes the Gitea pre-release
   `main-custom-<sha9>` (tag at that commit) with one asset per backend,
   `main-custom-<backend>-<sha9>.tar.gz` plus its `.sha256`. Only the newest 10 `main-custom-*`
   pre-releases and their tags are kept (`.gitea/scripts/release.sh`). A deployment that pins a
   release turns it into a full release (`PATCH /releases/{id}` with `{"prerelease": false}`);
   full releases are never pruned or replaced by a CI re-run, so the pinned tarball and its
   sha256 stay valid. The tarball holds `llama/`: `llama-server`, `llama-cli`,
   `llama-bench`, `llama-perplexity`, `test-backend-ops` and their `.so` files (RUNPATH `$ORIGIN`;
   Vulkan also ships the LunarG SDK `libvulkan.so.1`). Download:
   `https://gitea.house.nickistre.net/home/llama.cpp-custom/releases/download/main-custom-<sha9>/main-custom-<backend>-<sha9>.tar.gz`.
   CPU code is built for AVX2/FMA/F16C/BMI2 with `GGML_NATIVE=OFF`, the common set of the deploy
   hosts and CI runners, so the result does not depend on the runner. The toolchain (base image,
   apt packages, Vulkan SDK) is built once into
   `gitea.house.nickistre.net/home/llama.cpp-custom-builder:<backend>-<hash>`, keyed by the hash of
   `.gitea/docker/builders.Dockerfile`, so the per-commit jobs do not pull the CUDA and ROCm base
   images from Docker Hub (15-22 minutes each in the first CI run). A release is only published
   when all three backends build. Because `.gitea/workflows` exists, Gitea ignores the upstream
   `.github/workflows` on this branch. Tested: the Vulkan target built locally with podman, packed
   and unpacked as CI does, `test-backend-ops -b Vulkan0 -o ADD` 99/99 on hina's iGPU; the CUDA and
   ROCm targets compiled in CI. The same files are on `main-upstream-custom` as
   `feature/ci-binaries-up` (CUDA and ROCm only).

## About this fork

**TurboQuant** compresses the attention KV cache far beyond the standard `q8_0`, and adds WHT-rotated and ConvRot model-weight types. The method is data-oblivious online vector quantization ([TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate](https://arxiv.org/abs/2504.19874)) applied with a fixed 128x128 Walsh-Hadamard rotation (`GGML_OP_TURBO_WHT`): cache vectors are rotated before quantization (which Gaussianizes their distribution) and inverse-rotated after dequantization. Head dims that are not multiples of 128 are zero-padded.

Eleven fork-only GGML types (registered in `ggml/include/ggml.h`):

| Type     | Enum                       | Purpose                     | Size                   | Backends            |
|----------|----------------------------|-----------------------------|------------------------|---------------------|
| `turbo2` | `GGML_TYPE_TURBO2_0` (43)  | KV cache only               | 2.125 bits/value       | CPU, CUDA/HIP, Metal, Vulkan, SYCL |
| `turbo3` | `GGML_TYPE_TURBO3_0` (44)  | KV cache only               | 3.125 bits/value       | CPU, CUDA/HIP, Metal, Vulkan, SYCL |
| `turbo4` | `GGML_TYPE_TURBO4_0` (47)  | KV cache only               | 4.125 bits/value       | CPU, CUDA/HIP, Metal, Vulkan, SYCL |
| `turbo5` | `GGML_TYPE_TURBO5_0` (51)  | KV cache only               | 5.125 bits/value       | CPU, CUDA/HIP       |
| `turbo6` | `GGML_TYPE_TURBO6_0` (52)  | KV cache only               | 6.125 bits/value       | CPU, CUDA/HIP       |
| `TQ3_1S` | `GGML_TYPE_TQ3_1S` (45)    | model weights, WHT-rotated Lloyd-Max | 4.00 bits, block 32 | CPU, CUDA/HIP, Metal, Vulkan |
| `TQ4_1S` | `GGML_TYPE_TQ4_1S` (46)    | model weights, WHT-rotated Lloyd-Max | 5.00 bits, block 32 | CPU, CUDA/HIP, Metal, Vulkan |
| `TQ3_4S` | `GGML_TYPE_TQ3_4S` (53)    | model weights, TQ3_1S with 6-bit super-block scales | 3.50 bits, block 128 | CPU, CUDA/HIP |
| `Q8_CR`  | `GGML_TYPE_Q8_CR` (48)     | model weights, ConvRot      | 8.5 bits, group 256    | CPU, CUDA/HIP, Metal |
| `Q5_CR`  | `GGML_TYPE_Q5_CR` (49)     | model weights, ConvRot      | 5.5 bits, group 256    | CPU, CUDA/HIP, Metal |
| `Q6_CR`  | `GGML_TYPE_Q6_CR` (50)     | model weights, ConvRot      | 6.5625 bits, group 256 | CPU, CUDA/HIP, Metal |

The turbo KV cache blocks hold 128 values each: 34, 50, 66, 82 and 98 bytes for
`turbo2` to `turbo6`, which is where the bits/value figures above come from
(the `static_assert`s in `ggml/src/ggml-common.h` are the authority).
`Q8_CR` / `Q5_CR` / `Q6_CR` are
`Q8_0` / `Q5_0` / `Q6_K` blocks holding a group of 256 weights rotated with a
normalized Kronecker-Hadamard matrix; `mul_mat` rotates the other operand the
same way before the dot products. Vulkan and SYCL reject them.

Turbo KV cache types are **runtime-only**: they are never stored in model files. `TQ3_1S` / `TQ4_1S` / `TQ3_4S` and the `*_CR` types are first-class weight types usable in any GGUF via `llama-quantize`.

## Quick start

```sh
# Build from source (required for TurboQuant: upstream pre-built binaries do NOT include it)
# This is a CPU-only build; see docs/build.md for the CUDA, HIP, Metal, Vulkan and SYCL flags
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)

# Or build and run with Docker (docs/docker.md)
# Or download a binary built from THIS repository.
# Upstream releases (github.com/ggml-org/llama.cpp/releases) reject turbo types.
# The ghcr.io/ggml-org/llama.cpp images in docs/docker.md are upstream builds and do too.
```

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server with a compressed KV cache
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF -c 32768 -ngl 99 -ctk q8_0 -ctv turbo3
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve`" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
</table>

## TurboQuant KV cache

```bash
# CLI
llama-cli -m model.gguf -c 8192 -ngl 99 --cache-type-k q8_0 --cache-type-v turbo3

# OpenAI-compatible server (same flags)
llama-server -m model.gguf -c 32768 -ngl 99 --cache-type-k q8_0 --cache-type-v turbo3
```

| Type      | Bits/value | KV cache size vs f16 K/V |
|-----------|------------|--------------------------|
| `turbo2`  | 2.125      | up to 7.5x smaller       |
| `turbo3`  | 3.125      | up to 5.1x smaller       |
| `turbo4`  | 4.125      | up to 3.9x smaller       |
| `turbo5`  | 5.125      | up to 3.1x smaller       |
| `turbo6`  | 6.125      | up to 2.6x smaller       |

Any combination of `f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1` and `turbo2/3/4/5/6` for K and V is accepted by the flag parser of `llama-cli`, `llama-server`, `llama-bench` (`-ctk` / `-ctv`) and `llama-perplexity`. Which combinations actually have backend kernels is narrower and backend-dependent; [docs/KV-cache-quantization.md](docs/KV-cache-quantization.md) has the per-backend picture. K `q8_0` + V `turbo3` is the common starting point: the KV cache drops to about 36% of f16 K/V size.

Notes:

- Turbo types **require flash attention**. If FA is not enabled it is turned on automatically (a warning is printed). A quantized V cache with FA explicitly disabled is an error, but a turbo V cache never reaches that check because it turns FA on first.
- **Metal**: flash attention accepts exactly three mixed pairs: turbo K + turbo V, `q8_0` K + turbo V, and turbo K + `q8_0` V (`turbo` is `turbo2/3/4` here; `turbo5/6` have no Metal kernels). Any other mixed pair, an `f16` K cache with a turbo V cache included, trips the assert in `ggml_metal_op_flash_attn_ext` and aborts. This is the backend to keep in mind for the attention-sink note below.
- **MLA models (DeepSeek)**: there is no separate V cache (V is a view of K), so V rotation and padding are skipped, and the K and V cache types must be identical.
- **Attention-sink models (GPT-OSS and similar)**: even `q8_0` K changes output distributions, and lower-bit K degrades them further. Use `f16` K for these models. Validate a quantized V cache against an `f16` baseline with `llama-perplexity --kl-divergence`: short samples can stay fluent while token probabilities move.

Choosing a type:

- `turbo6`: highest-fidelity turbo option (2.6x smaller than f16), CUDA/HIP and CPU only.
- `turbo5`: between `turbo4` and `turbo6` (3.1x), CUDA/HIP and CPU only.
- `turbo4`: quality-first for the widely supported set (3.9x smaller than f16).
- `turbo3`: capacity sweet spot (5.1x).
- `turbo2`: maximum context in minimum VRAM (7.5x), most quality loss.

`turbo2`/`turbo3`/`turbo4` are the portable choices; `turbo5`/`turbo6` currently run on CUDA/HIP and CPU only.

Full usage, per-backend support and model-specific quality notes: [docs/KV-cache-quantization.md](docs/KV-cache-quantization.md). That doc is the source of truth for the environment knobs summarized below.

## TQ weight types (TQ3_1S / TQ4_1S)

```bash
# Quantize a model to WHT-rotated Lloyd-Max weight types
llama-quantize model-f16.gguf model-tq4.gguf TQ4_1S
llama-quantize model-f16.gguf model-tq3.gguf TQ3_1S
```

`TQ3_1S` (4.00 bpw) and `TQ4_1S` (5.00 bpw) are supported on CPU, CUDA/HIP (warp-cooperative `mmvq` with fused `dp4a`), Metal and Vulkan, and work in `llama-cli`, `llama-server`, `llama-bench` and `llama-perplexity`. ggml-sycl has no TQ kernels, and its generic dequantize path leaves the weights in the WHT-rotated domain, so TQ models are not supported on SYCL.

`TQ3_4S` (3.50 bpw) is `TQ3_1S` with four 32-value sub-blocks sharing one fp16 scale and 6-bit sub-scales. It is a `llama-quantize` target (`llama-quantize model-f16.gguf model-tq3_4s.gguf TQ3_4S`) with CPU and CUDA/HIP kernels (fused decode, and opt-in int8 MMQ prefill on CDNA, RDNA2 and RDNA3 with `GGML_TQ_MMQ=1`). Metal, Vulkan and SYCL do not claim its ops, so they run on the CPU.

On CUDA, `TQ4_1S` weights are converted to `q8_0` at load time by default (best prefill speed). Set `GGML_TQ_NATIVE=1` to keep them native: decode is about 30% faster and weight VRAM drops about 1.7x, but prefill is about 2x slower. Pick it for decode-heavy serving; keep the default for prefill-heavy or mixed workloads.

## Backend support (TurboQuant features)

| Feature                     | CUDA/HIP | Metal | Vulkan | SYCL | CPU | WebGPU |
|-----------------------------|----------|-------|--------|------|-----|--------|
| `turbo2/3/4` KV cache       | yes      | yes   | yes    | yes  | yes | no     |
| `turbo5/6` KV cache         | yes      | no    | no     | no   | yes | no     |
| Flash attention (turbo2/3/4) | yes     | yes   | yes    | yes  | yes | no     |
| Flash attention (turbo5/6)  | yes      | no    | no     | no   | yes | no     |
| `TQ3_1S` / `TQ4_1S` weights | yes      | yes   | yes    | no   | yes | no     |
| `TQ3_4S` weights            | yes      | no    | no     | no   | yes | no     |
| `Q8_CR` / `Q5_CR` / `Q6_CR` weights | yes | yes | no    | no   | yes | no     |
| `GGML_TQ_NATIVE`            | yes      | n/a   | n/a    | n/a  | n/a | n/a    |

## Environment knobs

| Variable                                  | Default | Effect |
|-------------------------------------------|---------|--------|
| `TURBO_LAYER_ADAPTIVE`                    | auto    | Layer-adaptive KV precision; mode 7 (Boundary V) auto-enables for `turbo2` V on models with 8+ layers |
| `TURBO_AUTO_ASYMMETRIC`                   | `1`     | Auto-select asymmetric K/V types for large-GQA models (`0` disables) |
| `TURBO_SPARSE_V`                          | `1`     | Sparse-V dequant skip in flash attention, Metal and `turbo3` V only (`0` disables) |
| `GGML_TQ_NATIVE`                          | unset   | CUDA: `1` keeps `TQ4_1S` weights native instead of converting them to `q8_0` at load |
| `GGML_CUDA_FUSE_CHAIN`                    | unset   | CUDA: `0` disables elementwise chain fusion |
| `GGML_CUDA_Q8CACHE`                       | unset   | CUDA: `0` disables the per-graph shared q8_1 activation cache in `mmvq` |
| `LLAMA_ATTN_ROT_K_OVERRIDE` / `LLAMA_ATTN_ROT_V_OVERRIDE` | off | Enable optional upstream attention rotation for K / V (TurboQuant manages its own rotation) |
| `LLAMA_ATTN_ROT_K_NROT`                   | `64`    | Rotation size for the optional upstream K path (`0` = upstream default) |
| `LLAMA_ATTN_ROT_DISABLE`                  | `0`     | Hard lock-out: force rotation off on both sides (`1` disables) |

This is a summary for users. [docs/KV-cache-quantization.md](docs/KV-cache-quantization.md) is the source of truth for these variables; if the doc and the code ever disagree, the code wins and both need fixing in the same PR.

## Common problems

- `Unsupported cache type: turbo3`: you are running an upstream pre-built binary. Build this repository instead. The `ghcr.io/ggml-org/llama.cpp` images in [docs/docker.md](docs/docker.md) count as upstream binaries.
- Crash or abort on the first turbo KV write (Metal NULL-pipeline deref, Vulkan SET_ROWS abort): stale binary; update to the latest fork build.
- Abort in the Metal flash attention kernel with a turbo cache: the K/V pair is not one of turbo+turbo, `q8_0`+turbo or turbo+`q8_0` (turbo = `turbo2/3/4`). Use one of those, or an `f16` V cache with `f16` K.
- NaN or garbage output with `TQ4_1S` weights on CUDA: the fused TQ kernels, which only `GGML_TQ_NATIVE=1` enters, had NaN bugs. Build a current fork revision and leave `GGML_TQ_NATIVE` unset; the default load-time `q8_0` conversion does not use them.
- Output looks fluent but token probabilities changed: attention-sink model. Use `f16` K (not available with a turbo V cache on Metal) and compare with `llama-perplexity --kl-divergence` before blaming the codec.
- `not supported [backend]` lines or `0/0 tests passed` in `test-backend-ops`: the cases for your change were skipped, not passed.

## Scope and focus

This fork is not a superset of upstream. Upstream tracks a very wide range of hardware, models and features; this fork keeps a narrower, curated focus:

- **Backends**: the TurboQuant work is developed and tested for CPU, CUDA, HIP (AMD), Metal (Apple silicon), Vulkan and SYCL. Other upstream backends (CANN, MUSA, OpenCL, OpenVINO, ZenDNN, WebGPU, RPC, etc.) are inherited from the upstream base but are not a focus and receive no extra validation here.
- **Models**: new model support is brought in from upstream when it adds benefit (for example attention shapes or GQA/MLA variants that exercise the turbo paths), not across the board.
- **Features**: upstream changes are usually cherry-picked where they add benefit, and fork features (turbo cache types, TQ and ConvRot weight types) are where the extra kernel and test investment goes. There has been one wholesale upstream sync, `a34005435` (upstream `15586e2d7`, Aug 2026, PR #287); treat further bulk syncs as a decision to make deliberately, not a default.

Plain C/C++ implementation on top of the [ggml](https://github.com/ggml-org/ggml) library, no external runtime dependencies; upstream build instructions still apply, see [docs/build.md](docs/build.md).

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md) (upstream images, no TurboQuant)
- [KV cache quantization with TurboQuant](docs/KV-cache-quantization.md)
- [SYCL backend](docs/backend/SYCL.md) (`turbo2/3/4` KV cache only, no TQ weights)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [Models](docs/models.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches and merge PRs
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information
- **Fork development rules**: test gates, coverage limits, known pitfalls and the git sync workflow live in [AGENTS.md](AGENTS.md). Read it before touching quantization or backend code.
- Issue triage: report TurboQuant-specific issues (turbo/TQ cache types, TQ weights, kernel crashes) in this repository; report general llama.cpp issues upstream.

## License

This project is licensed under [MIT](LICENSE), the same as upstream. All TurboQuant additions in this fork are under the same license.

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [stb-image](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [miniaudio.h](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
