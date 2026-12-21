import glob
import os
import shutil
import signal
import socket
import tempfile
import threading
import time

import random
import re

import pytest
from utils import *

N_VOCAB = int(os.environ.get("LLAMA_TEST_N_VOCAB", "128"))

pytestmark = pytest.mark.skipif(not os.environ.get("LLAMA_TEST_MODEL"),
                                reason="set LLAMA_TEST_MODEL to a local GGUF to run the prompt cache disk tests")


# The failure paths of the disk tier: the folder set removed or made unwritable while the server runs, a second server
# started on a folder whose first owner's directory was deleted, and a server killed mid-save. A failed write must drop
# the entry and keep serving; a lock must keep a second server out even after the directory it guards is gone.

def toks(seed, n):
    rng = random.Random(seed)
    return [rng.randrange(4, N_VOCAB) for _ in range(n)]


def complete_tokens(s, prompt_tokens):
    res = s.make_request("POST", "/completion", data={
        "prompt": prompt_tokens, "cache_prompt": True, "id_slot": 0, "return_tokens": True,
        "temperature": 0.0, "top_k": 1, "n_predict": 16, "ignore_eos": True,
    })
    assert res.status_code == 200, res.body
    return res.body


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def make_server(tmp_path, **kwargs):
    s = ServerPreset.tinyllama2()
    s.server_port = free_port()
    s.model_hf_repo = None
    s.model_hf_file = None
    s.model_file = os.environ["LLAMA_TEST_MODEL"]
    s.n_ctx = 8192
    s.n_batch = 512
    s.n_predict = 16
    s.temperature = 0.0
    s.server_slots = True
    s.n_slots = 1
    s.debug = True
    s.cache_ram = int(os.environ.get("LLAMA_TEST_CACHE_RAM_MIB", "1"))
    fd, s.log_path = tempfile.mkstemp(suffix=".log", dir=tmp_path)
    os.close(fd)
    for k, v in kwargs.items():
        setattr(s, k, v)
    return s


def prompt(tag, n_words=300):
    return f"Document {tag}. " + " ".join(f"item{i} value{(i * 7 + len(tag)) % 97}" for i in range(n_words)) + " Summary:"


def complete(s, text):
    res = s.make_request("POST", "/completion", data={"prompt": text, "cache_prompt": True, "id_slot": 0})
    assert res.status_code == 200
    return res.body["timings"]


def read_log(s):
    with open(s.log_path) as f:
        return f.read()


def wait_for_log(s, text, n=1, timeout=60):
    # the log keeps every line since start: wait until text has appeared at least n times
    deadline = time.time() + timeout
    while time.time() < deadline:
        if read_log(s).count(text) >= n:
            return
        time.sleep(0.05)
    raise AssertionError(f"'{text}' did not appear {n} time(s) in the server log")


def e_folders(disk_folder):
    return sorted(n for n in os.listdir(str(disk_folder)) if n[:1] == "e" and n[1:].isdigit())


def serving(s):
    res = s.make_request("GET", "/health")
    return res.status_code == 200


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores directory permissions")
def test_read_only_folder_set_drops_entries_and_keeps_serving(tmp_path):
    # a janitor or a permissions change makes the folder set unwritable while the server runs. Every spill and save
    # must fail the same way: the entry is dropped, the request is answered, and the server stays up.
    disk_folder = tmp_path / "disk_folder"
    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_min_mib=1, cache_ram=1)
    s.start()
    complete(s, prompt("A"))
    complete(s, prompt("B"))                       # evicts A to disk while the folder is still writable
    assert e_folders(disk_folder), "precondition: A was spilled"

    os.chmod(disk_folder, 0o555)
    try:
        for tag in ("C", "D", "E"):                # each evicts the one before it, and each spill must fail
            complete(s, prompt(tag))
        assert serving(s)
        log = read_log(s)
        assert "dropping the entry" in log or "cannot create" in log, log[-2000:]
        # the failed write leaves no half-written folder behind
        assert len(e_folders(disk_folder)) <= 1, e_folders(disk_folder)
    finally:
        os.chmod(disk_folder, 0o755)
    s.stop()


def test_folder_set_removed_mid_run_keeps_serving(tmp_path):
    # the janitor case: the whole directory vanishes while the server is up. The next spill must not take the server
    # down, and whatever it does next must be visible in the log.
    disk_folder = tmp_path / "disk_folder"
    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_min_mib=1, cache_ram=1)
    s.start()
    complete(s, prompt("A"))
    complete(s, prompt("B"))
    assert e_folders(disk_folder), "precondition: A was spilled"
    wait_for_log(s, "spilled e", n=1)                   # settle the background write, then the janitor comes

    shutil.rmtree(disk_folder)
    for tag in ("C", "D", "E"):
        complete(s, prompt(tag))
    assert serving(s)

    # A was on the removed folder: asking for it again must answer (re-prefill is fine), never crash
    complete(s, prompt("A"))
    assert serving(s)
    log = read_log(s)
    assert "Segmentation" not in log and "Aborted" not in log
    s.stop()


@pytest.mark.parametrize("suffix", ["", "/"])
def test_lock_outlives_a_removed_folder_set(tmp_path, suffix):
    # the lock sits beside the folder set, not inside it, so deleting the folder set does not release the lock. A
    # second server pointed at the same path must still be refused, and must write nothing there.
    disk_folder = tmp_path / "disk_folder"
    a = make_server(tmp_path, cache_disk_dir=str(disk_folder) + suffix, cache_disk_min_mib=1, cache_ram=1)
    a.start()
    complete(a, prompt("A"))
    complete(a, prompt("B"))                       # A has spilled something into the folder set
    wait_for_log(a, "spilled e", n=1)                   # the spill is written in the background: let it finish first
    shutil.rmtree(disk_folder)

    (tmp_path / "b").mkdir()
    b = make_server(tmp_path / "b", cache_disk_dir=str(disk_folder) + suffix, cache_disk_min_mib=1, cache_ram=1)
    b.start()
    complete(b, prompt("X"))
    complete(b, prompt("Y"))
    assert "held by another server" in read_log(b), read_log(b)[-2000:]
    assert e_folders(disk_folder) == [], "the second server wrote into a folder set it does not own"
    b.stop()
    a.stop()


def test_killed_mid_save_is_reclaimed_on_restart(tmp_path):
    # a real SIGKILL while a save is writing, not a hand-made aftermath: whatever folder the killed process left must
    # be reclaimed by the next start, and the next start must serve normally.
    disk_folder = tmp_path / "disk_folder"
    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_min_mib=1, cache_ram=1)
    s.start()
    complete(s, prompt("A"))

    # a big eviction gives the spill something to be killed in the middle of
    big = prompt("BIG", n_words=6000)
    worker = threading.Thread(target=lambda: s.make_request("POST", "/completion",
                              data={"prompt": big, "cache_prompt": True, "id_slot": 0}), daemon=True)
    worker.start()
    seen = []
    deadline = time.time() + 60
    while time.time() < deadline and not seen:
        seen = e_folders(disk_folder)
        time.sleep(0.01)
    assert seen, "no folder appeared to kill in"
    s.process.send_signal(signal.SIGKILL)
    s.process.wait(timeout=10)
    worker.join(timeout=10)

    (tmp_path / "restart").mkdir()
    t = make_server(tmp_path / "restart", cache_disk_dir=str(disk_folder), cache_disk_min_mib=1, cache_ram=1)
    t.start()
    assert not (set(seen) & set(e_folders(disk_folder))), "the killed save's folder survived the restart"
    complete(t, prompt("A"))
    assert serving(t)
    t.stop()


@pytest.mark.skipif(not os.environ.get("LLAMA_TEST_SMALL_FS_DIR"),
                    reason="needs a small mounted filesystem: set LLAMA_TEST_SMALL_FS_DIR (e.g. a 64 MiB loop mount, root to make it)")
def test_disk_full_mid_spill_drops_entry_and_keeps_serving(tmp_path):
    # ENOSPC is a different path from the --cache-disk-max-mib policy cap: the write itself fails
    small = os.environ["LLAMA_TEST_SMALL_FS_DIR"]
    disk_folder = os.path.join(small, "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1, cache_ram=1)
    s.start()
    for i in range(6):
        complete(s, prompt(f"F{i}", n_words=3000))
    assert serving(s)
    assert "dropping the entry" in read_log(s) or "failed" in read_log(s), read_log(s)[-2000:]
    s.stop()


def test_back_to_back_evictions_all_land_complete(tmp_path):
    # the spills run on a worker thread: a burst of evictions must answer every request, write every folder it
    # reports, and leave no folder without its side-car behind
    disk_folder = tmp_path / "disk_folder"
    # a 3 MiB RAM budget against ~2 MiB states: every switch between the two conversations evicts the other to disk
    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_min_mib=1, cache_ram=3, n_ctx=2048)
    s.start()
    # four conversations rotating through one slot, each turn growing: a 3 MiB budget holds two of them, so every
    # switch evicts one to the folder set
    convs = {k: toks(10 + i, 600) for i, k in enumerate("ABCD")}
    for turn in range(3):
        for name in "ABCD":
            body = complete_tokens(s, convs[name])
            convs[name] = convs[name] + body["tokens"] + toks(100 + turn * 4 + ord(name), 100)
    assert serving(s)
    s.stop()

    log = read_log(s)
    assert "failed" not in log.replace("failed (target state)", ""), log[-2000:]
    assert "spilled e" in log, "nothing spilled, so the test proves nothing"
    # every folder left on disk is one the log reports as spilled whole: none was left half written by the worker
    spilled = {f"e{i}" for i in re.findall(r"spilled e(\d+) to disk", log)}
    left = set(e_folders(disk_folder))
    assert left <= spilled, f"folders on disk the log never reported as spilled: {sorted(left - spilled)}"


@pytest.mark.parametrize("async_save", [False, True])
def test_oversized_saves_go_through_the_spill_worker_unless_sync_save(tmp_path, async_save):
    # by default a state too big for RAM is written by the spill worker; --cache-disk-sync-save restores the synchronous
    # save ("disk state save" lines). The default gives "spilled" lines and no synchronous saves.
    disk_folder = tmp_path / "disk_folder"
    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_min_mib=1, cache_ram=1, n_ctx=2048,
                    cache_disk_sync_save=not async_save)
    s.start()
    convs = {k: toks(20 + i, 800) for i, k in enumerate("AB")}
    for turn in range(2):
        for name in "AB":
            body = complete_tokens(s, convs[name])
            convs[name] = convs[name] + body["tokens"] + toks(200 + turn * 2 + ord(name) % 7, 100)
    assert serving(s)
    s.stop()

    log = read_log(s)
    sync_saves = log.count("disk state save:")
    spills = log.count("spilled e")
    assert sync_saves + spills > 0, "nothing reached a folder, so the test proves nothing"
    if async_save:
        assert sync_saves == 0, f"{sync_saves} synchronous saves in the default mode"
    else:
        assert sync_saves > 0, "no synchronous saves with --cache-disk-sync-save: the comparison proves nothing"


def test_async_spill_appends_to_the_folder_of_the_turn_it_replaces(tmp_path):
    # a conversation is saved when the slot turns to the next task, so two conversations alternate and each turn
    # saves the previous one. The spill of a longer turn takes over the folder that turn wrote before and keeps
    # the rows the two states agree on ("appended"); with nothing to extend it writes "full"
    disk_folder = tmp_path / "disk_folder"
    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_min_mib=1, cache_ram=1, n_ctx=2048)
    s.start()
    convs = {k: toks(20 + i, 800) for i, k in enumerate("XY")}
    for turn in range(3):
        for name in "XY":
            body = complete_tokens(s, convs[name])
            convs[name] = convs[name] + body["tokens"] + toks(200 + turn * 3 + ord(name) % 5, 100)
    wait_for_log(s, "spilled e", n=4)                   # X1, Y1, X2, Y2 spilled by the time Y3 is in flight
    assert serving(s)
    s.stop()

    log = read_log(s)
    assert "to disk: full," in log, "a first save had nothing to append to and should have written full"
    assert "to disk: appended," in log, "the second turn of a conversation did not extend its folder"
    # turn 3 of X loads the folder turn 2 appended to: two different loads of e1, the older and the extended one
    assert log.count("disk state load: e1") >= 2, "the extended folder was not reloaded"


def test_append_falls_back_to_a_full_write_when_the_folder_is_damaged(tmp_path):
    # a janitor truncating a segment file must not poison the save: the spill notices the folder no longer matches
    # the rows it wants to keep, writes the state in full, and leaves a folder that still loads
    disk_folder = tmp_path / "disk_folder"
    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_min_mib=1, cache_ram=1, n_ctx=2048)
    s.start()
    convs = {k: toks(20 + i, 800) for i, k in enumerate("XY")}
    body = complete_tokens(s, convs["X"])
    convs["X"] = convs["X"] + body["tokens"] + toks(200, 100)
    complete_tokens(s, convs["Y"])                      # the switch to Y spilled X turn 1, full
    wait_for_log(s, "spilled e", n=1)

    e1 = next(disk_folder.glob("e*"))
    segs = [f for f in (e1 / "tgt").iterdir() if f.is_file() and f.name != "manifest" and f.stat().st_size > 0]
    assert segs, "the spilled folder holds no KV segment, so the test proves nothing"
    kv = max(segs, key=lambda f: f.stat().st_size)      # the KV rows segment, not a small whole-state one
    os.truncate(kv, kv.stat().st_size // 2)             # damage: the folder cannot keep its rows any more

    body = complete_tokens(s, convs["X"])               # Y -> X: the slot takes X turn 2
    convs["X"] = convs["X"] + body["tokens"] + toks(300, 100)
    complete_tokens(s, convs["Y"])                      # X -> Y: X turn 2 spills, and must refuse the damaged folder
    wait_for_log(s, "spilled e", n=3)                   # X turn 1, Y turn 1, and the X turn 2 spill under test
    assert serving(s)
    s.stop()

    log = read_log(s)
    assert "to disk: appended," not in log, "a spill appended to a folder it should not have trusted"
    assert log.count("to disk: full,") >= 3, "the damaged folder did not get a fresh full save"
