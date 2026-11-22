import os
import tempfile
import pytest
from utils import *

server: ServerProcess

# long enough for tinygemma3 (sliding window attention) to create two ~20 MiB checkpoints on a ~23 MiB state
PROMPT_A = " ".join(f"word{i}" for i in range(400))

PROMPT_B = "The little girl had a red ball."


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinygemma3()
    server.n_slots = 1
    server.n_ctx = 2048
    server.n_predict = 4
    server.temperature = 0.0
    server.ctx_checkpoints = 64
    server.checkpoint_min_step = 0
    fd, server.log_path = tempfile.mkstemp(suffix='.log')
    os.close(fd)


def complete(prompt: str) -> int:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    return res.body["timings"]["prompt_n"]


def test_prompt_cache_trims_checkpoints():
    global server
    # the state fits the limit, the state plus all of its checkpoints does not
    server.cache_ram = 50
    server.start()

    n_a = complete(PROMPT_A)
    assert n_a > 1000

    # takes the only slot, so A moves to the prompt cache with only its newest checkpoint
    complete(PROMPT_B)

    # A is restored from the cache instead of processed again
    assert complete(PROMPT_A + " more words here") < n_a // 4

    with open(server.log_path) as f:
        log = f.read()
    assert "keeping the newest" in log
    assert "MiB, skipping" not in log


def test_prompt_cache_skips_state_over_limit():
    global server
    # the state alone does not fit, so nothing is cached and A is processed again
    server.cache_ram = 10
    server.start()

    n_a = complete(PROMPT_A)
    complete(PROMPT_B)
    assert complete(PROMPT_A + " more words here") > n_a // 2

    with open(server.log_path) as f:
        log = f.read()
    assert "MiB, skipping" in log
    assert "keeping the newest" not in log
