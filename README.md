# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## About this branch

`main-upstream-custom` is upstream `ggml-org/llama.cpp` `master` at `309dc3403` (2026-12-07)
plus the server features of `main-custom` (the TurboQuant fork build), re-ported onto upstream's
server code, and upstream fixes picked after that base (item 7). It is the build for internal
deployments that want current upstream model and backend support without the TurboQuant KV-cache
and weight types. Each item is a separate branch off `309dc3403`, merged here with a merge commit,
and lists its branch, its commits and the `main-custom` or upstream commits it came from.
`git log --first-parent 309dc3403..` lists the merges, and `git log --no-merges 309dc3403..` lists
every commit this branch adds to upstream.

Upstream's prompt cache and slot selection moved to `tools/server/server-slot-sched.cpp`, and
checkpoints are shared between the slot and the prompt cache by reference (upstream
[PR #30137](https://github.com/ggml-org/llama.cpp/pull/30137)), so these are re-ports, not
cherry-picks. Not carried over from `main-custom`: the TurboQuant base (turbo2-6 KV types, TQ
weight types, `--moe-cache`, KV streaming), and the backports `backport/cuda-mmq` and
`backport/kv-partial-only`, which this upstream base already has
([#29941](https://github.com/ggml-org/llama.cpp/pull/29941),
[#29953](https://github.com/ggml-org/llama.cpp/pull/29953),
[#30514](https://github.com/ggml-org/llama.cpp/pull/30514)).

1. **Auto-save/restore slot state** (`feature/slot-autosave-up`: `8732d2838`, `dbaf7b763`; from
   `main-custom` `8722cc7a8`, `4933289db`, `240f02cb1`, `b33ddfc61`) - adapted from the
   auto-save/restore commit in
   [European-tech's PR #20822](https://github.com/ggml-org/llama.cpp/pull/20822) (open,
   unmerged upstream). With `--slot-save-path` set, each slot is saved on exit to its own file
   (`<model>[-mtmd].slotN`) and restored on the next start of the same model, so a llama-swap
   model swap or a host restart does not force a full prompt re-prefill. Uses upstream's slot
   file format (tokens, checkpoint appendix, draft state) instead of the fork's `.ckpt` sidecar,
   so slots holding image or audio tokens are saved too. The old file of a slot is removed
   before each save, and the shared per-model file of older builds is not restored. Skipped
   while the context is not loaded (sleeping).
2. **Prompt cache disk tier** (`--cache-disk N`, MiB, `-1` = no limit; `feature/disk-cache-up`:
   `e4dc67433`; from `main-custom` `7cf79867b`, `fee24481f`, `4b924522e`) - entries evicted from
   the `--cache-ram` prompt cache are written to `--slot-save-path` instead of dropped, and the
   whole RAM cache plus every slot is written there on exit or sleep. A returning conversation
   restores from disk instead of re-prefilling. When enabled it replaces the per-slot
   auto-save/restore above. Each file holds a key of the model files and KV settings. With
   `--cache-disk-shared`, the size limit covers every server using the same `--slot-save-path`
   (e.g. all llama-swap models): the oldest entries of any model are removed first, and entries
   with another key are kept instead of deleted. Differences from `main-custom`: the slot
   scheduler also sees the disk entries (`has_better()`), a disk entry is removed only after its
   state is applied, and the file format is v2 (checkpoints carry the speculative state, v1
   files are removed as unusable). Entries with media or a LoRA config stay RAM-only. Branch
   feature, nothing upstream; the request it answers is
   [issue #20697](https://github.com/ggml-org/llama.cpp/issues/20697).
3. **Keep the newest checkpoints in an over-limit prompt cache entry**
   (`fix/prompt-cache-checkpoint-trim-up`: `be82fb5aa`; cherry-pick of `main-custom`
   `1fd118e48`) - `server_prompt_cache::alloc()` used to skip a whole entry when its state plus
   context checkpoints exceeded `--cache-ram`, so long sessions on hybrid-recurrent models were
   never cached. Now only a state that is over the limit on its own is skipped (but see item 5).
   Otherwise the entry keeps the newest checkpoints that fit (log: `keeping the newest N of M
   checkpoints`). Branch fix, nothing upstream; upstream
   [PR #24649](https://github.com/ggml-org/llama.cpp/pull/24649) (closed unmerged) took the
   opposite approach of dropping checkpoints from cache entries.
4. **Decode-overflow parking** (`--decode-overflow-policy off|newest|largest|least-output`,
   default `off`; `feature/decode-overflow-parking-up`: `6c2325a34`; from `main-custom`
   `2bffcda05`, `b1c4c3a34`) - ported from the sample commits in
   [ggml-org/llama.cpp discussion #31976](https://github.com/ggml-org/llama.cpp/discussions/31976)
   (proposal only, nothing merged upstream). With `--kv-unified`, a decode that runs out of KV
   cells normally fails every active session with "Context size has been exceeded". With the
   policy set, one session is saved to the `--cache-ram` prompt cache and deferred, the others
   keep decoding, and it resumes from the cache when there is room, as one uninterrupted
   response to the client. `--decode-overflow-reserve N` holds back sessions that would leave N
   or fewer cells free. Requires `--kv-unified` and `--cache-ram`. New against `main-custom`:
   works with MTP speculative decoding (the drafter's per-sequence state moves with the parked
   session); it turns itself off with a warning for EAGLE3, DFlash or DSpark drafting. Also
   defers a prompt-cache restore that fails for lack of cells while other slots decode, instead
   of re-prefilling the whole prompt.
5. **Over-limit prompt cache entries go straight to disk**
   (`feature/prompt-cache-disk-stream-up`: `e328460b8`; same change as `main-custom`
   `e6be6268a`) - with `--cache-disk` on, a slot state larger than the whole `--cache-ram` limit
   used to be skipped (log: `exceeds cache size limit ..., skipping`), so a long session (e.g. a
   2.2 GiB state at ~140k tokens against `--cache-ram 2048`) was lost when its slot was reused.
   Now it is written to the disk tier (log: `..., writing it to disk`) through a new fork-only
   API, `llama_state_seq_write_fp()`, which streams the sequence state to a `FILE *` one tensor
   chunk at a time, so the state is never copied whole into host RAM. Disk restore streams back
   the same way (`llama_state_seq_read_fp()`); before, every disk restore allocated the full
   state in RAM. The `.pcache-*` file format does not change. Without `--cache-disk` the entry
   is still skipped. Tested on CPU only so far.
6. **Minimum checkpoints before the disk tier takes an entry** (`--cache-ram-min-checkpoints N`,
   default `1`; `feature/prompt-cache-min-checkpoints-up`: `e577c74e7`, `288767458`; same change as
   `main-custom` `3ba96749d`, `826f9eac0`) - item 3 keeps an entry in RAM by dropping its oldest checkpoints,
   down to none (log: `keeping the newest 0 of 3 checkpoints`). A recurrent or SWA state without a
   checkpoint can only be extended, so re-sending the same or a shorter prompt re-processes it from
   token 0, and the dropped checkpoints are gone for good when the entry later moves to disk. With
   `--cache-disk` on, an entry that would keep fewer than N checkpoints (capped at the number it
   has; `-1` = all) is written whole to the disk tier instead (log: `..., writing it to disk with
   all M checkpoints`). The default `1` only acts when an entry would keep none, and models
   without checkpoints are not affected; `0` restores the old trimming. If the disk tier cannot
   take it (no `--cache-disk`, media tokens, a LoRA config, over the `--cache-disk` limit), the
   entry is trimmed as before. Tested on CPU only so far.
7. **Sparse flash attention decode for a q8_0 K/V cache** (`feature/cuda-q8-sparse-fa-up`:
   `4faad42bf`; cherry-pick of upstream `9b2d8001a`,
   [PR #33682](https://github.com/ggml-org/llama.cpp/pull/33682), merged after this branch's base) -
   at decode, the qwen4exp sparse-attention layers attend to ~2k indexer-selected cells. CUDA ran
   that through the sparse MMA kernel for an f16 cache only; a q8_0 cache took the dense vec kernel
   over every cell, so decode slowed down with depth. Now only the selected rows are converted to
   f16 and the same sparse kernel runs. CUDA files only, no `src/` or server change. Tested on nagi
   (RTX 2070 Mobile, sm_75): `test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT` 4659/4659 passed,
   including the q8_0 sparse cases (Qwen QSA shape at kv 32768). `llama-bench` tg128, Qwen4-35B-A3B
   UD-Q4_K_XL, `-ctk q8_0 -ctv q8_0 -fa 1 -ncmoe 99`: 14.9 -> 24.0 t/s at depth 131072, 22.5 -> 23.8
   at 32768, 24.0 -> 22.5 at 8192, 24.5 -> 23.2 at 0. Depth 0 does not take the new path, so the
   ~5% drop at 0 and 8192 is within this run's drift (not separated by a rerun).
8. **Binary releases built by Gitea Actions** (`feature/ci-binaries-up`: `9b3698d9a`, `635639af8`,
   `03415c28d`, `a78330d0c`, `15e5540f1`; same files as `main-custom` `f39d73b40`, `6a3d5e395`,
   `64a763f9e`, `768e380f8`) - `.gitea/workflows/binaries.yaml` builds every push to this branch
   for CUDA (sm_75), ROCm (gfx1100) and Vulkan (taki's Vulkan backend for `build: up` models such
   as Qwen4), and publishes the Gitea pre-release `main-upstream-custom-<sha9>`
   (tag at that commit) with one asset per backend, `main-upstream-custom-<backend>-<sha9>.tar.gz`
   plus its `.sha256`. Only the newest 10 `main-upstream-custom-*` pre-releases and their tags are
   kept (`.gitea/scripts/release.sh`). A deployment that pins a release turns it into a full
   release (`PATCH /releases/{id}` with `{"prerelease": false}`); full releases are never pruned or
   replaced by a CI re-run, so the pinned tarball and its sha256 stay valid. The tarball holds
   `llama/`: `llama-server`, `llama-cli`,
   `llama-bench`, `llama-perplexity`, `test-backend-ops`, their `.so` files (RUNPATH `$ORIGIN`) and
   `moe-cache-tune.py` (Vulkan also ships the LunarG SDK `libvulkan.so.1`). Download:
   `https://gitea.house.nickistre.net/home/llama.cpp-custom/releases/download/main-upstream-custom-<sha9>/main-upstream-custom-<backend>-<sha9>.tar.gz`.
   CPU code is built for AVX2/FMA/F16C/BMI2 with `GGML_NATIVE=OFF`, the common set of the deploy
   hosts and CI runners. The toolchain comes from the builder images shared with `main-custom`
   (`home/llama.cpp-custom-builder:<backend>-<hash>`). A release is only published when all
   backends build. Because `.gitea/workflows` exists, Gitea ignores the upstream
   `.github/workflows` on this branch. The workflow differs from `main-custom` only in its branch
   filter.

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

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
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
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
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
