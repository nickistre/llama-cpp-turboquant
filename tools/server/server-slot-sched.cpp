#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <system_error>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

// 64-bit file offsets, entries can be larger than 2 GiB
static bool file_seek(FILE * f, int64_t pos) {
#ifdef _WIN32
    return _fseeki64(f, pos, SEEK_SET) == 0;
#else
    return fseeko(f, (off_t) pos, SEEK_SET) == 0;
#endif
}

static int64_t file_tell(FILE * f) {
#ifdef _WIN32
    return _ftelli64(f);
#else
    return (int64_t) ftello(f);
#endif
}

// disk entries hold text tokens only; a media placeholder (LLAMA_TOKEN_NULL) never matches
// b is read by index, since get_tokens() asserts on any server with an mtmd context
static size_t tokens_common_prefix(const llama_tokens & a, const server_tokens & b) {
    const size_t n = std::min(a.size(), b.size());

    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            return i;
        }
    }

    return n;
}

// v2: checkpoints carry the speculative state blob
static constexpr uint32_t PROMPT_CACHE_DISK_MAGIC   = 0x50434450; // "PDCP"
static constexpr uint32_t PROMPT_CACHE_DISK_VERSION = 2;

struct prompt_cache_disk_header {
    uint32_t magic    = 0;
    uint32_t version  = 0;
    uint64_t n_key    = 0;
    uint64_t n_tokens = 0;
    uint64_t n_main   = 0;
    uint64_t n_drft   = 0;
};

// read the header, the key and the token list, leave f at the state data
static bool prompt_cache_disk_read_head(FILE * f, prompt_cache_disk_header & hdr, std::string & key, llama_tokens & tokens) {
    bool ok = fread(&hdr, sizeof(hdr), 1, f) == 1 &&
              hdr.magic == PROMPT_CACHE_DISK_MAGIC && hdr.version == PROMPT_CACHE_DISK_VERSION &&
              hdr.n_key <= (1ull << 20) && hdr.n_tokens <= (1ull << 32) && hdr.n_main <= (1ull << 38) && hdr.n_drft <= (1ull << 38);

    if (ok) {
        key.resize(hdr.n_key);
        ok = hdr.n_key == 0 || fread(key.data(), 1, hdr.n_key, f) == hdr.n_key;
    }

    if (ok) {
        tokens.resize(hdr.n_tokens);
        ok = hdr.n_tokens == 0 || fread(tokens.data(), sizeof(llama_token), hdr.n_tokens, f) == hdr.n_tokens;
    }

    return ok;
}

template <typename Buf>
static bool prompt_cache_disk_write_buf(FILE * f, const Buf & buf) {
    const uint64_t n = buf.size();
    return fwrite(&n, sizeof(n), 1, f) == 1 && (n == 0 || fwrite(buf.data(), 1, n, f) == n);
}

template <typename Buf>
static bool prompt_cache_disk_read_buf(FILE * f, Buf & buf) {
    uint64_t n = 0;
    // refuse absurd blob sizes (16 GiB per blob)
    if (fread(&n, sizeof(n), 1, f) != 1 || n > (1ull << 34)) {
        return false;
    }
    buf.resize(n);
    return n == 0 || fread(buf.data(), 1, n, f) == n;
}

static bool prompt_cache_disk_write_checkpoints(FILE * f, const std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints) {
    const uint32_t count = (uint32_t) checkpoints.size();

    bool ok = fwrite(&count, sizeof(count), 1, f) == 1;

    for (const auto & ckpt : checkpoints) {
        const auto & cur = *ckpt;

        ok = ok && fwrite(&cur.n_tokens, sizeof(cur.n_tokens), 1, f) == 1;
        ok = ok && fwrite(&cur.pos_min,  sizeof(cur.pos_min),  1, f) == 1;
        ok = ok && fwrite(&cur.pos_max,  sizeof(cur.pos_max),  1, f) == 1;
        ok = ok && prompt_cache_disk_write_buf(f, cur.data_tgt);
        ok = ok && prompt_cache_disk_write_buf(f, cur.data_dft);
        ok = ok && prompt_cache_disk_write_buf(f, cur.data_spec);
    }

    return ok;
}

static bool prompt_cache_disk_read_checkpoints(FILE * f, std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints) {
    uint32_t count = 0;

    bool ok = fread(&count, sizeof(count), 1, f) == 1 && count <= 1024;

    std::list<std::shared_ptr<const common_prompt_checkpoint>> loaded;

    for (uint32_t i = 0; ok && i < count; ++i) {
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;
        cur.id_task = -1; // not created by a task

        ok = ok && fread(&cur.n_tokens, sizeof(cur.n_tokens), 1, f) == 1;
        ok = ok && fread(&cur.pos_min,  sizeof(cur.pos_min),  1, f) == 1;
        ok = ok && fread(&cur.pos_max,  sizeof(cur.pos_max),  1, f) == 1;
        ok = ok && prompt_cache_disk_read_buf(f, cur.data_tgt);
        ok = ok && prompt_cache_disk_read_buf(f, cur.data_dft);
        ok = ok && prompt_cache_disk_read_buf(f, cur.data_spec);
        ok = ok && !cur.data_tgt.empty();

        loaded.push_back(std::move(ckpt));
    }

    if (ok) {
        checkpoints = std::move(loaded);
    }

    return ok;
}

// stable across builds, unlike std::hash
static uint64_t fnv1a_64(const std::string & str) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const unsigned char c : str) {
        h = (h ^ c) * 0x100000001b3ull;
    }
    return h;
}

static bool ends_with_tmp(const std::string & fname) {
    return fname.size() >= 4 && fname.compare(fname.size() - 4, 4, ".tmp") == 0;
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

void server_prompt_cache::remove_contained(const server_prompt & prompt) {
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (prompt.lora.empty()) {
        for (auto it = disk_states.begin(); it != disk_states.end();) {
            auto it_next = std::next(it);

            if (tokens_common_prefix(it->tokens, prompt.tokens) == it->tokens.size()) {
                SRV_TRC(" - removing obsolete disk cached prompt with length %zu\n", it->tokens.size());

                disk_remove(it);
            }

            it = it_next;
        }
    }
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft, bool * already_cached, bool * to_disk) {
    if (already_cached) {
        *already_cached = false;
    }
    if (to_disk) {
        *to_disk = false;
    }

    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            // a longer entry is not the same state
            if (already_cached) {
                *already_cached = it->prompt.tokens.size() == prompt.tokens.size();
            }
            return nullptr;
        }
    }

    if (prompt.lora.empty()) {
        for (auto it = disk_states.begin(); it != disk_states.end(); ++it) {
            if (tokens_common_prefix(it->tokens, prompt.tokens) == prompt.tokens.size()) {
                // another server may have removed the file
                std::error_code ec;
                if (!std::filesystem::exists(it->path, ec)) {
                    disk_states.erase(it);
                    break;
                }

                SRV_TRC("%s", " - prompt is already in the disk cache, skipping\n");
                return nullptr;
            }
        }
    }

    const size_t state_size_kv = state_size_tgt + state_size_dft;

    // skip over-limit entries to avoid disturbing the cache, or write them straight to disk
    if (limit_size > 0 && state_size_kv > limit_size) {
        if (to_disk && !disk_prefix.empty() && disk_can_write(prompt)) {
            SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, writing it to disk\n",
                    state_size_kv / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
            *to_disk = true;
            return nullptr;
        }

        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_kv / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // keep the newest checkpoints that fit with the state - they are the nearest to the cached tail,
    // and a continuing prompt restores from the state alone, so an entry without the oldest ones
    // is still better than no entry
    size_t checkpoints_size    = 0;
    size_t checkpoints_dropped = 0;
    auto it_ckpt_first = prompt.checkpoints.end();
    while (it_ckpt_first != prompt.checkpoints.begin()) {
        const size_t ckpt_size = (*std::prev(it_ckpt_first))->size();
        if (limit_size > 0 && state_size_kv + checkpoints_size + ckpt_size > limit_size) {
            break;
        }
        checkpoints_size += ckpt_size;
        --it_ckpt_first;
    }

    const size_t n_ckpt_kept = std::distance(it_ckpt_first, prompt.checkpoints.end());
    if (n_ckpt_kept < prompt.checkpoints.size()) {
        for (auto it = prompt.checkpoints.begin(); it != it_ckpt_first; ++it) {
            checkpoints_dropped += (*it)->size();
        }

        // too few checkpoints left: write the full entry to disk if it fits there, else keep the trimmed one in RAM
        const size_t n_ckpt_min = min_checkpoints < 0 ? prompt.checkpoints.size() : std::min<size_t>(min_checkpoints, prompt.checkpoints.size());
        const size_t size_full  = state_size_kv + checkpoints_size + checkpoints_dropped;
        if (n_ckpt_kept < n_ckpt_min && to_disk && !disk_prefix.empty() && disk_can_write(prompt) &&
            (disk_limit_size == 0 || size_full <= disk_limit_size)) {
            SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, writing it to disk with all %zu checkpoints (RAM would keep %zu, minimum %zu)\n",
                    size_full / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), prompt.checkpoints.size(), n_ckpt_kept, n_ckpt_min);
            *to_disk = true;
            return nullptr;
        }

        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, keeping the newest %zu of %zu checkpoints (%.3f MiB dropped)\n",
                size_full / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0),
                n_ckpt_kept, prompt.checkpoints.size(), checkpoints_dropped / (1024.0 * 1024.0));
    }

    const size_t state_size_new = state_size_kv + checkpoints_size;

    remove_contained(prompt);

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            evict_oldest();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ std::list<std::shared_ptr<const common_prompt_checkpoint>>(it_ckpt_first, prompt.checkpoints.end()),
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    const auto it_best = find_better(prompt, tokens_new, lora_new, lcp);
    if (it_best != states.cend()) {
        return true;
    }

    if (disk_states.empty()) {
        return false;
    }

    float f_keep = 0.0f;
    float f_sim  = 0.0f;
    get_best_scores(prompt, tokens_new, lora_new, it_best, lcp, f_keep, f_sim);

    return disk_find_better(tokens_new, lora_new, f_keep, f_sim) != disk_states.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);

    if (!disk_states.empty()) {
        float f_keep = 0.0f;
        float f_sim  = 0.0f;
        get_best_scores(prompt, tokens_new, lora_new, it_found, lcp_best, f_keep, f_sim);

        const auto it_disk = disk_find_better(tokens_new, lora_new, f_keep, f_sim);
        if (it_disk != disk_states.cend()) {
            const std::string path = it_disk->path;

            // a file that cannot be read is dropped, and the RAM result is used instead
            if (disk_load(it_disk, prompt, tokens_new, ctx_tgt, ctx_dft, id_slot)) {
                return true;
            }
            if (std::any_of(disk_states.begin(), disk_states.end(), [&](const auto & cur) { return cur.path == path; })) {
                // the state was read but could not be applied, keep the entry for a retry
                return false;
            }
        }
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            evict_oldest();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            evict_oldest();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    if (!disk_prefix.empty()) {
        SRV_INF("prompt cache: %zu prompts on disk, %.1f MiB (limit %.1f MiB)\n",
                disk_states.size(), disk_size() / (1024.0 * 1024.0), disk_limit_size / (1024.0 * 1024.0));
    }

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_prompt_cache disk tier
//

size_t server_prompt_cache::disk_size() const {
    size_t res = 0;

    for (const auto & state : disk_states) {
        res += state.size;
    }

    return res;
}

std::string server_prompt_cache::disk_name_prefix() const {
    return string_format("%s.pcache-%016llx-", disk_prefix.c_str(), (unsigned long long) fnv1a_64(disk_key));
}

void server_prompt_cache::evict_oldest() {
    if (!disk_prefix.empty()) {
        disk_write(states.front());
    }

    states.pop_front();
}

bool server_prompt_cache::disk_can_write(const server_prompt & prompt) const {
    return !prompt.tokens.has_media() && prompt.lora.empty();
}

bool server_prompt_cache::disk_write(const server_prompt_cache_state & state) {
    if (state.data.main.empty() || !disk_can_write(state.prompt)) {
        return false;
    }

    const auto & data = state.data;

    // no media here (checked above), so the text tokens are the full token list
    return disk_write_entry(state.prompt.tokens.get_text_tokens(), state.prompt.checkpoints, data.main.size(), data.drft.size(), [&](FILE * f) {
        return fwrite(data.main.data(), 1, data.main.size(), f) == data.main.size() &&
               (data.drft.empty() || fwrite(data.drft.data(), 1, data.drft.size(), f) == data.drft.size());
    });
}

bool server_prompt_cache::disk_write_seq(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id, size_t size_main, size_t size_drft) {
    if (disk_prefix.empty() || size_main == 0 || !disk_can_write(prompt)) {
        return false;
    }

    // the new entry replaces its prefixes; with the slot state on the device, a failed write loses only these copies
    remove_contained(prompt);

    return disk_write_entry(prompt.tokens.get_text_tokens(), prompt.checkpoints, size_main, size_drft, [&](FILE * f) {
        return llama_state_seq_write_fp(ctx_tgt, f, seq_id, LLAMA_STATE_SEQ_FLAGS_NONE) == size_main &&
               (size_drft == 0 || llama_state_seq_write_fp(ctx_dft, f, seq_id, LLAMA_STATE_SEQ_FLAGS_NONE) == size_drft);
    });
}

bool server_prompt_cache::disk_write_entry(const llama_tokens & tokens, const std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints,
                                           size_t n_main, size_t n_drft, const std::function<bool(FILE *)> & write_data) {
    size_t size_new = n_main + n_drft;
    for (const auto & ckpt : checkpoints) {
        size_new += ckpt->size();
    }

    if (disk_limit_size > 0 && size_new > disk_limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds disk cache size limit %.3f MiB, dropping\n",
                size_new / (1024.0 * 1024.0), disk_limit_size / (1024.0 * 1024.0));
        return false;
    }

    disk_make_room(size_new);

    const int64_t t_start = ggml_time_us();

    const std::string path = disk_name_prefix() + std::to_string(disk_seq++);

    // write to a temporary name first, so other servers never index a partial file
    const std::string path_tmp = path + ".tmp";

    FILE * f = fopen(path_tmp.c_str(), "wb");
    if (f == nullptr) {
        SRV_WRN("failed to open %s for writing, dropping prompt cache entry\n", path_tmp.c_str());
        return false;
    }

    prompt_cache_disk_header hdr;
    hdr.magic    = PROMPT_CACHE_DISK_MAGIC;
    hdr.version  = PROMPT_CACHE_DISK_VERSION;
    hdr.n_key    = disk_key.size();
    hdr.n_tokens = tokens.size();
    hdr.n_main   = n_main;
    hdr.n_drft   = n_drft;

    bool ok = fwrite(&hdr, sizeof(hdr), 1, f) == 1;
    ok = ok && (hdr.n_key == 0 || fwrite(disk_key.data(), 1, hdr.n_key, f) == hdr.n_key);
    ok = ok && (hdr.n_tokens == 0 || fwrite(tokens.data(), sizeof(llama_token), hdr.n_tokens, f) == hdr.n_tokens);
    ok = ok && write_data(f);
    ok = ok && prompt_cache_disk_write_checkpoints(f, checkpoints);
    ok = (fclose(f) == 0) && ok;

    std::error_code ec;
    if (ok) {
        std::filesystem::rename(path_tmp, path, ec);
        ok = !ec;
    }

    if (!ok) {
        SRV_WRN("failed to write %s, dropping prompt cache entry\n", path.c_str());
        std::filesystem::remove(path_tmp, ec);
        return false;
    }

    disk_states.push_back({ tokens, path, size_new });

    SRV_INF("prompt cache: moved %zu tokens (%.3f MiB) to disk in %.2f s: %s\n",
            tokens.size(), size_new / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1e6, path.c_str());

    return true;
}

void server_prompt_cache::disk_make_room(size_t size_new) {
    if (disk_limit_size == 0) {
        return;
    }

    if (!disk_shared) {
        while (!disk_states.empty() && disk_size() + size_new > disk_limit_size) {
            SRV_WRN(" - making room on disk, removing oldest entry %s (size = %.3f MiB)\n",
                    disk_states.front().path.c_str(), disk_states.front().size / (1024.0 * 1024.0));

            disk_remove(disk_states.begin());
        }
        return;
    }

    namespace fs = std::filesystem;

    struct file_info {
        fs::file_time_type time;
        std::string        path;
        size_t             size;
    };

    std::vector<file_info> files;
    size_t total = 0;

    std::error_code ec;
    for (const auto & entry : fs::directory_iterator(fs::path(disk_prefix).parent_path(), ec)) {
        const std::string fname = entry.path().filename().string();
        if (fname.find(".pcache-") == std::string::npos || ends_with_tmp(fname) || !entry.is_regular_file(ec)) {
            continue;
        }

        const size_t size = entry.file_size(ec);
        files.push_back({ entry.last_write_time(ec), entry.path().string(), size });
        total += size;
    }

    std::sort(files.begin(), files.end(), [](const file_info & a, const file_info & b) { return a.time < b.time; });

    for (const auto & file : files) {
        if (total + size_new <= disk_limit_size) {
            break;
        }

        SRV_WRN(" - making room on shared disk, removing oldest entry %s (size = %.3f MiB)\n",
                file.path.c_str(), file.size / (1024.0 * 1024.0));

        fs::remove(file.path, ec);
        total -= file.size;

        auto it = std::find_if(disk_states.begin(), disk_states.end(), [&](const auto & state) { return state.path == file.path; });
        if (it != disk_states.end()) {
            disk_states.erase(it);
        }
    }
}

void server_prompt_cache::disk_remove(std::list<server_prompt_cache_disk_state>::iterator it) {
    std::error_code ec;
    std::filesystem::remove(it->path, ec);

    disk_states.erase(it);
}

void server_prompt_cache::disk_init(const std::string & prefix, const std::string & key, int32_t limit_size_mib, bool shared, bool has_drft) {
    namespace fs = std::filesystem;

    disk_prefix     = prefix;
    disk_key        = key;
    disk_limit_size = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
    disk_shared     = shared;
    disk_states.clear();

    const fs::path    base = fs::path(prefix);
    const std::string name = base.filename().string() + ".pcache-";
    const std::string own  = fs::path(disk_name_prefix()).filename().string();

    std::vector<std::pair<fs::file_time_type, server_prompt_cache_disk_state>> found;

    std::error_code ec;
    for (const auto & entry : fs::directory_iterator(base.parent_path(), ec)) {
        const std::string fname = entry.path().filename().string();
        if (fname.rfind(name, 0) != 0 || !entry.is_regular_file(ec)) {
            continue;
        }

        const std::string path = entry.path().string();

        // leftover of an interrupted write, or an entry with another key
        const bool is_tmp = ends_with_tmp(fname);
        if (is_tmp || fname.rfind(own, 0) != 0) {
            if (is_tmp ? fname.rfind(own, 0) == 0 : !shared) {
                SRV_WRN("prompt cache: removing unusable disk entry %s\n", path.c_str());
                fs::remove(path, ec);
            }
            continue;
        }

        const uint64_t seq = strtoull(fname.c_str() + own.size(), nullptr, 10);
        disk_seq = std::max(disk_seq, seq + 1);

        prompt_cache_disk_header hdr;
        std::string file_key;
        llama_tokens tokens;

        FILE * f = fopen(path.c_str(), "rb");
        const bool ok = f != nullptr && prompt_cache_disk_read_head(f, hdr, file_key, tokens);
        if (f != nullptr) {
            fclose(f);
        }

        // also drop entries saved with other model files or settings, or a different draft model setup
        if (!ok || tokens.empty() || file_key != key || (hdr.n_drft > 0) != has_drft) {
            SRV_WRN("prompt cache: removing unusable disk entry %s\n", path.c_str());
            fs::remove(path, ec);
            continue;
        }

        found.push_back({ entry.last_write_time(ec), { std::move(tokens), path, (size_t) entry.file_size(ec) } });
    }

    std::sort(found.begin(), found.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    for (auto & cur : found) {
        disk_states.push_back(std::move(cur.second));
    }

    disk_make_room(0);

    SRV_INF("prompt cache: disk tier enabled at %s*, %zu prompts, %.1f MiB (limit %.1f MiB%s)\n",
            disk_name_prefix().c_str(), disk_states.size(), disk_size() / (1024.0 * 1024.0), disk_limit_size / (1024.0 * 1024.0), shared ? ", shared" : "");
}

void server_prompt_cache::disk_flush() {
    if (disk_prefix.empty()) {
        return;
    }

    while (!states.empty()) {
        evict_oldest();
    }
}

void server_prompt_cache::get_best_scores(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new,
        std::list<server_prompt_cache_state>::const_iterator it_best, int lcp, float & f_keep, float & f_sim) const {
    // same base as find_better: an empty slot keeps nothing, so any entry wins
    if (it_best != states.cend()) {
        f_keep = float(lcp) / it_best->prompt.tokens.size();
    } else {
        const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);
        f_keep = is_empty ? -1.0f : float(lcp) / prompt.tokens.size();
    }

    f_sim = float(lcp) / tokens_new.size();
}

std::list<server_prompt_cache_disk_state>::const_iterator server_prompt_cache::disk_find_better(const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, float f_keep_best, float f_sim_best) const {
    auto it_best = disk_states.cend();

    // disk entries are made without lora
    if (lora_should_clear_cache({}, lora_new)) {
        return it_best;
    }

    for (auto it = disk_states.cbegin(); it != disk_states.cend(); ++it) {
        const size_t lcp_cur = tokens_common_prefix(it->tokens, tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - disk prompt with length %7zu, lcp = %7zu, f_keep = %.3f, f_sim = %.3f\n", it->tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;

            it_best = it;
        }
    }

    return it_best;
}

bool server_prompt_cache::disk_load(std::list<server_prompt_cache_disk_state>::const_iterator it_disk, server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    // an empty erase gives a mutable iterator to the same entry
    const auto it = disk_states.erase(it_disk, it_disk);

    SRV_TRC(" - found better prompt on disk: %s\n", it->path.c_str());

    const int64_t t_start = ggml_time_us();

    prompt_cache_disk_header hdr;
    std::string file_key;
    llama_tokens tokens;
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the state data is streamed into the context, so check the checkpoints after it first:
    // a bad file then never touches the slot
    FILE * f = fopen(it->path.c_str(), "rb");
    bool ok = f != nullptr && prompt_cache_disk_read_head(f, hdr, file_key, tokens) && file_key == disk_key && tokens == it->tokens;
    const int64_t pos_data = ok ? file_tell(f) : -1;
    ok = ok && pos_data >= 0 && file_seek(f, pos_data + hdr.n_main + hdr.n_drft);
    ok = ok && prompt_cache_disk_read_checkpoints(f, checkpoints);
    ok = ok && file_seek(f, pos_data);
    ok = ok && (ctx_dft != nullptr || hdr.n_drft == 0);

    if (!ok) {
        if (f != nullptr) {
            fclose(f);
        }

        // with a shared disk another server may have removed the file
        SRV_WRN("failed to read prompt cache entry %s, removing it\n", it->path.c_str());
        disk_remove(it);
        return false;
    }

    // on failure the entry is kept, the caller can free cells and retry
    if (llama_state_seq_read_fp(ctx_tgt, f, hdr.n_main, id_slot, 0) != hdr.n_main) {
        SRV_ERR("failed to restore state from %s\n", it->path.c_str());
        fclose(f);
        return false;
    }

    if (hdr.n_drft > 0 && (!file_seek(f, pos_data + hdr.n_main) || llama_state_seq_read_fp(ctx_dft, f, hdr.n_drft, id_slot, 0) != hdr.n_drft)) {
        SRV_WRN("failed to restore draft state from %s\n", it->path.c_str());
        fclose(f);
        return false;
    }

    fclose(f);

    prompt = server_prompt {
        server_tokens(tokens, tokens_new.has_mtmd),
        std::move(checkpoints),
        {},
    };

    // the entry now lives in the slot
    disk_remove(it);

    SRV_INF("prompt cache: restored %zu tokens from disk in %.2f s\n", tokens.size(), (ggml_time_us() - t_start) / 1e6);

    return true;
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
