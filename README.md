# llama.cpp

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp)](https://github.com/ggml-org/llama.cpp/releases)
[![Server](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml/badge.svg)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml/badge.svg)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml/badge.svg)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[manifesto](https://github.com/ggml-org/llama.cpp/discussions/205) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/issues?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Abartowski1182%20OR%20author%3Ahipudding%20OR%20author%3AServeurpersoCom%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3A0cc4m%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3Aallozaur%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Alhez%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming)%20sort%3Aupdated-desc) / [dev branches](https://github.com/ggml-org/llama.cpp-dev/blob/master/README-features.md) / [compile times](https://github.com/ggml-org/llama.cpp-dev/blob/master/README-compile-times.md) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## About this branch

`main-custom` combines the following on top of upstream `ggml-org/llama.cpp`,
to serve as the standard build for internal deployments (`home-kubernetes/llamacpp`,
`llamacpp-amd`). Each item after the base is a separate branch off the TurboQuant base
`4185b90a0`, merged here with a merge commit. Each item lists its branch, the commits
that make it up, and the upstream PR, issue or discussion it came from.
`git log --first-parent 4185b90a0..` lists the merges, and `git log --no-merges 4185b90a0..`
lists every commit this branch adds to the TurboQuant base.

1. **Base: TurboQuant** - [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)
   (`feature/turboquant-kv-cache`, rebased onto `4185b90a0` on 2026-11-16). Adds the
   turbo2-6 KV-cache quantization types, Vulkan/ROCm support, multimodal `llama-server`, an
   opt-in `--moe-cache` expert cache for CPU-offloaded MoE models (see
   `docs/backend/MOE-CACHE.md`), and opt-in block KV streaming (`--kv-stream-arena-mib`) to
   bound VRAM at long context.
2. **Auto-save/restore slot state** (`feature/slot-autosave`: `3e6655409`, `1ab2c4d96`) - adapted from the
   auto-save/restore commit in
   [European-tech's PR #20822](https://github.com/ggml-org/llama.cpp/pull/20822) (open,
   unmerged upstream). Retargeted to call this fork's native checkpoint-sidecar mechanism
   (`checkpoints_save_sidecar`/`checkpoints_load_sidecar`) instead of the PR's own, since
   TurboQuant already has equivalent checkpoint persistence. Saves each slot's KV state +
   context checkpoints to `--slot-save-path` on process exit and restores them on the next
   load of the same model, so a router-mode model hot-swap (or host restart) doesn't force a
   full prompt re-prefill. `1ab2c4d96` gates it on slot content (`has_media()`) instead of on
   whether the model has an mmproj, the rule upstream
   [PR #25076](https://github.com/ggml-org/llama.cpp/pull/25076) set for the manual `/slots`
   API. On a multimodal model, text-only slots are saved and image/audio slots are skipped,
   and the state file gets a `-mtmd` suffix. The same commit caps the `.ckpt` sidecar read at
   restore to 8 GiB (`LLAMA_CKPT_SIDECAR_MAX_MIB`, `0` = no cap). Over the cap, the sidecar is
   skipped and restore falls back to the tip checkpoint, which works around a crash restoring
   12+ GiB sidecars.
3. **Prompt cache disk tier** (`--cache-disk N`, MiB, `-1` = no limit; `feature/disk-cache`,
   built on `feature/slot-autosave`: `2e84f63e8`, `159f786c6`, `10bab22d7`) - entries evicted from
   the `--cache-ram` prompt cache are written to `--slot-save-path` instead of dropped, and the
   whole RAM cache plus every slot is written there on exit or sleep. A returning conversation
   restores from disk instead of re-prefilling, so many concurrent sessions on one `--parallel 1`
   model no longer evict each other. The disk index is rebuilt on startup; when enabled it
   replaces the per-slot auto-save/restore above. Entries holding media are not written. Writes
   happen only on eviction and exit, so a crash loses the entries still in RAM. With
   `--cache-disk-shared` (`159f786c6`), the size limit covers every server using the same `--slot-save-path`
   (e.g. all llama-swap models): the oldest entries of any model are removed first, and entries
   saved with other model files or settings are kept instead of deleted. `10bab22d7` fixes an
   abort on the first disk write or lookup on any server started with `--mmproj`. Branch
   feature, nothing upstream; the request it answers is
   [issue #20697](https://github.com/ggml-org/llama.cpp/issues/20697).
4. **Upstream CUDA MMQ fixes** (`backport/cuda-mmq`: `795fe09c0`, `b907904fe`) - cherry-picked from upstream: "fix MMQ memory fault if
   n_expert >> n_ubatch" ([#29941](https://github.com/ggml-org/llama.cpp/pull/29941)) and "fix MMQ
   out-of-bounds reads" ([#29953](https://github.com/ggml-org/llama.cpp/pull/29953)). #29953 was
   ported by hand, because this branch predates upstream's `prec_src1` plumbing.
5. **Decode-overflow parking** (`--decode-overflow-policy off|newest|largest|least-output`,
   default `off`; `feature/decode-overflow-parking`: `9b9d5d650`, `d285e4342`) - ported from the sample commits in
   [ggml-org/llama.cpp discussion #31976](https://github.com/ggml-org/llama.cpp/discussions/31976)
   (proposal only, nothing merged upstream). With `--kv-unified`, a decode that runs out of KV
   cells normally fails every active session with "Context size has been exceeded". With the
   policy set, one session (the newest, the one with the largest KV extent, or the one with the
   least output) is saved to the `--cache-ram` prompt cache and deferred, the others keep
   decoding, and it resumes from the cache when there is room. Its sampler (grammar, reasoning
   budget, RNG) moves with it, and the client sees one uninterrupted response with normal token
   counts and timings. Parked sessions resume ahead of new requests, on any free slot. On a
   multimodal model, text-only sessions park like any other; a session holding image or audio
   tokens is never parked (`d285e4342`; before it, parking never picked a session on an mmproj
   model and aborted the server when it did). `--decode-overflow-reserve N` holds back sessions that would leave N or fewer cells free.
   Requires `--kv-unified` and `--cache-ram`. It turns itself off with a warning for the KV-stream
   arena and for MTP, EAGLE3, DFlash or DSpark drafting. The same commit makes a prompt-cache
   restore that fails for lack of cells clear the idle slots and retry, or wait for a busy slot
   to finish, instead of re-prefilling the whole prompt. Tested on CPU only so far.
6. **Keep the newest checkpoints in an over-limit prompt cache entry** (`fix/prompt-cache-checkpoint-trim`: `2d1196c57`) -
   `server_prompt_cache::alloc()` used to skip a whole entry when its state plus context
   checkpoints exceeded `--cache-ram`, so long sessions on hybrid-recurrent models were never
   cached and re-prefilled after their slot was reused. Now only a state that is over the
   limit on its own is skipped. Otherwise the entry keeps the newest checkpoints that fit
   (log: `keeping the newest N of M checkpoints`). Branch fix, nothing upstream; upstream
   [PR #24649](https://github.com/ggml-org/llama.cpp/pull/24649) (closed unmerged) took the
   opposite approach of dropping checkpoints from cache entries.
7. **Checkpoint memory with a draft model** (`backport/kv-partial-only`: `35d82a7dc`) - cherry-pick of upstream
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

## Quick start

A few options to get `llama.cpp` installed on your machine:

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon [In Progress]](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [stb-image](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [miniaudio.h](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
