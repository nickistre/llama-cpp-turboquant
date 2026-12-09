#pragma once

#include "server-common.h"
#include "server-task.h"

#include <functional>
#include <list>
#include <memory>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// prompt cache entry on disk, only the token list stays in memory
struct server_prompt_cache_disk_state {
    llama_tokens tokens;
    std::string  path;
    size_t       size;
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // disk tier: entries evicted from RAM are written here instead of dropped
    std::list<server_prompt_cache_disk_state> disk_states;

    // file name prefix, empty = disk tier disabled
    std::string disk_prefix;

    // the model files and settings, entries with another key are not used
    std::string disk_key;

    // the size limit covers the entries of all servers in the directory, and entries with another key are kept
    bool disk_shared = false;

    // in bytes, 0 = no limit
    size_t disk_limit_size = 0;

    // write an entry to disk instead of keeping fewer than this many of its checkpoints in RAM, -1 = all
    int32_t min_checkpoints = 1;

    uint64_t disk_seq = 0;

    size_t size() const;

    size_t n_tokens() const;

    size_t disk_size() const;

    // already_cached is set when an entry holds exactly this prompt, so the caller may drop its copy
    // to_disk is set when the entry is over the RAM limit (or would keep fewer than min_checkpoints) and the caller should write it with disk_write_seq
    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft, bool * already_cached = nullptr, bool * to_disk = nullptr);

    // write the state of a sequence straight to the disk tier, without a copy in RAM
    bool disk_write_seq(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id, size_t size_main, size_t size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();

    // scan the prefix + ".pcache-*" files and index the ones with a matching key
    void disk_init(const std::string & prefix, const std::string & key, int32_t limit_size_mib, bool shared, bool has_drft);

    // write all RAM entries to disk (on exit and sleep)
    void disk_flush();

private:
    // remove the oldest RAM entry, write it to disk if the disk tier is enabled
    void evict_oldest();

    bool disk_write(const server_prompt_cache_state & state);

    // media chunks and lora configs are not stored on disk
    bool disk_can_write(const server_prompt & prompt) const;

    // write_data writes n_main + n_drft bytes of state data
    bool disk_write_entry(const llama_tokens & tokens, const std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints,
                          size_t n_main, size_t n_drft, const std::function<bool(FILE *)> & write_data);

    // remove the RAM and disk entries that are a prefix of the prompt
    void remove_contained(const server_prompt & prompt);

    // remove the oldest entries until size_new fits in the limit
    void disk_make_room(size_t size_new);

    // file name prefix of the entries with the current key
    std::string disk_name_prefix() const;

    void disk_remove(std::list<server_prompt_cache_disk_state>::iterator it);

    // the disk entry that beats f_keep_best and f_sim_best for `tokens_new`, disk_states.end() if none
    std::list<server_prompt_cache_disk_state>::const_iterator disk_find_better(const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, float f_keep_best, float f_sim_best) const;

    // f_keep and f_sim of the start that find_better returned
    void get_best_scores(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new,
            std::list<server_prompt_cache_state>::const_iterator it_best, int lcp, float & f_keep, float & f_sim) const;

    // restore a disk entry into the slot `id_slot`, false if the state could not be applied
    bool disk_load(std::list<server_prompt_cache_disk_state>::const_iterator it, server_prompt & prompt, const server_tokens & tokens_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
