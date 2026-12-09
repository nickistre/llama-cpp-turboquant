import glob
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


def disk_entries() -> list[str]:
    return glob.glob(os.path.join(server.slot_save_path, "*.pcache-*"))


@pytest.mark.parametrize("min_checkpoints", [2, 5, -1])
def test_prompt_cache_min_checkpoints_writes_to_disk(min_checkpoints: int):
    global server
    # RAM keeps only 1 of the 2 checkpoints, below the minimum, so A goes to disk with both
    server.cache_ram = 50
    server.slot_save_path = tempfile.mkdtemp()
    server.cache_disk = -1
    server.cache_ram_min_checkpoints = min_checkpoints
    server.start()

    n_a = complete(PROMPT_A)
    assert n_a > 1000
    complete(PROMPT_B)

    with open(server.log_path) as f:
        log = f.read()
    assert "writing it to disk with all 2 checkpoints" in log
    assert "keeping the newest" not in log
    files = disk_entries()
    assert len(files) == 1
    assert os.path.getsize(files[0]) > 50 * 1024 * 1024

    assert complete(PROMPT_A + " more words here") < n_a // 4
    with open(server.log_path) as f:
        assert "tokens from disk" in f.read()


@pytest.mark.parametrize("min_checkpoints", [0, 1])
def test_prompt_cache_min_checkpoints_met_trims(min_checkpoints: int):
    global server
    # RAM keeps 1 checkpoint, which meets the minimum, so A stays in RAM
    server.cache_ram = 50
    server.slot_save_path = tempfile.mkdtemp()
    server.cache_disk = -1
    server.cache_ram_min_checkpoints = min_checkpoints
    server.start()

    n_a = complete(PROMPT_A)
    complete(PROMPT_B)
    assert complete(PROMPT_A + " more words here") < n_a // 4

    with open(server.log_path) as f:
        log = f.read()
    assert "keeping the newest 1 of 2" in log
    assert "writing it to disk" not in log
    assert len(disk_entries()) == 0


@pytest.mark.parametrize("min_checkpoints", [None, 0])
def test_prompt_cache_min_checkpoints_default(min_checkpoints: int | None):
    global server
    # the state fits, but not with any checkpoint: by default A goes to disk with both, 0 trims to none
    server.cache_ram = 30
    server.slot_save_path = tempfile.mkdtemp()
    server.cache_disk = -1
    server.cache_ram_min_checkpoints = min_checkpoints
    server.start()

    n_a = complete(PROMPT_A)
    complete(PROMPT_B)
    # the entry ends with the generated tokens, so this prompt needs a checkpoint to roll back to
    n_next = complete(PROMPT_A + " more words here")

    with open(server.log_path) as f:
        log = f.read()
    if min_checkpoints is None:
        assert "writing it to disk with all 2 checkpoints (RAM would keep 0, minimum 1)" in log
        assert "keeping the newest" not in log
        assert "tokens from disk" in log
        assert n_next < n_a // 4
    else:
        assert "keeping the newest 0 of 2" in log
        assert "writing it to disk" not in log
        assert len(disk_entries()) == 0
        assert n_next > n_a // 2


def test_prompt_cache_min_checkpoints_no_disk_trims():
    global server
    # without the disk tier the minimum cannot be met, and a trimmed entry is better than none
    server.cache_ram = 50
    server.cache_ram_min_checkpoints = -1
    server.start()

    n_a = complete(PROMPT_A)
    complete(PROMPT_B)
    assert complete(PROMPT_A + " more words here") < n_a // 4

    with open(server.log_path) as f:
        log = f.read()
    assert "keeping the newest" in log
    assert "writing it to disk" not in log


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
