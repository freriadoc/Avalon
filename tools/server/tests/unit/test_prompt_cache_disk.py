# Tests for write-through disk prompt states (--cache-disk-min-mib with --cache-disk-dir): large states are saved to a
# folder per entry and updated incrementally (only new KV rows are appended).
#
# Needs a model: LLAMA_TEST_MODEL=<gguf>, ideally a hybrid (attention + recurrent) one. Prompts are token id lists, so
# random-weight models without a real tokenizer work (e.g. from `test-llama-archs -a qwen3next -o DIR`; raise their
# context_length metadata to >= 8192). Run CPU-only with HIP_VISIBLE_DEVICES= / CUDA_VISIBLE_DEVICES=.
import glob
import os
import random
import re
import socket
import tempfile

import pytest
from utils import *

pytestmark = pytest.mark.skipif(not os.environ.get("LLAMA_TEST_MODEL"),
                                reason="set LLAMA_TEST_MODEL to a local GGUF to run the disk prompt cache tests")

N_VOCAB = int(os.environ.get("LLAMA_TEST_N_VOCAB", "128"))


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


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
    s.cache_ram = 1
    fd, s.log_path = tempfile.mkstemp(suffix=".log", dir=tmp_path)
    os.close(fd)
    for k, v in kwargs.items():
        setattr(s, k, v)
    return s


def toks(seed, n):
    rng = random.Random(seed)
    # avoid the lowest ids (special tokens of the test vocab)
    return [rng.randrange(4, N_VOCAB) for _ in range(n)]


def complete(s, prompt_tokens, cache_prompt=True):
    res = s.make_request("POST", "/completion", data={
        "prompt": prompt_tokens, "cache_prompt": cache_prompt, "id_slot": 0,
        "return_tokens": True, "temperature": 0.0, "top_k": 1, "n_predict": 16, "ignore_eos": True,
    })
    assert res.status_code == 200, res.body
    return res.body


def read_log(s):
    with open(s.log_path) as f:
        return f.read()


def run_conversations(s, n_turns=3, n_first=1500, n_turn=200):
    """two conversations that alternate on one slot; each turn appends the reply and new user tokens"""
    convs = {"A": toks(1, n_first), "B": toks(2, n_first)}
    out = []
    for turn in range(n_turns):
        for name in ("A", "B"):
            body = complete(s, convs[name])
            out.append((name, turn, len(convs[name]), body["timings"]["cache_n"], body["tokens"]))
            convs[name] = convs[name] + body["tokens"] + toks(100 + turn * 2 + (name == "B"), n_turn)
    return out


def disk_lines(log):
    return [l for l in log.splitlines() if "disk state" in l]


@pytest.mark.parametrize("draft", [False, True])
def test_alternating_conversations_append_and_match_ram_cache(tmp_path, draft):
    # draft: the same model as a speculative draft model, so a second (draft) context state is saved too
    extra = {"model_draft": os.environ["LLAMA_TEST_MODEL"], "spec_type": "draft-simple"} if draft else {}
    disk_folder = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1, **extra)
    s.start()
    disk = run_conversations(s)
    log = read_log(s)
    s.stop()

    lines = disk_lines(log)
    print("\n".join(lines))
    saves = [l for l in lines if "disk state save" in l]
    loads = [l for l in lines if "disk state load" in l]
    assert len(saves) >= 4 and len(loads) >= 4

    # from the second save of each conversation on, only the new rows are written
    appends = [l for l in saves if " append, wrote" in l]
    assert len(appends) >= 3, "\n".join(saves)
    for l in appends:
        m = re.search(r"wrote ([0-9.]+) MiB of ([0-9.]+) MiB", l)
        assert float(m.group(1)) < 0.6 * float(m.group(2)), l

    # each later turn reuses the whole previous conversation
    for name, turn, n_prompt, cache_n, _ in disk:
        if turn > 0:
            assert cache_n >= n_prompt - 200 - 16 - 1, (name, turn, n_prompt, cache_n)

    # the same requests with the cache in RAM give the same tokens
    s2 = make_server(tmp_path, cache_ram=1024, **extra)
    s2.start()
    ram = run_conversations(s2)
    s2.stop()
    assert [x[4] for x in disk] == [x[4] for x in ram]
    assert [x[3] for x in disk] == [x[3] for x in ram]


def test_no_cache_reference(tmp_path):
    # informational: the outputs without any prompt cache (prompts processed in other batch splits may differ in the
    # last bits on some models, so this compares the first turn and reports the rest)
    disk_folder = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1)
    s.start()
    disk = run_conversations(s, n_turns=2)
    s.stop()

    s2 = make_server(tmp_path, cache_ram=0)
    s2.start()
    convs = {"A": toks(1, 1500), "B": toks(2, 1500)}
    same = []
    for turn in range(2):
        for name in ("A", "B"):
            body = complete(s2, convs[name], cache_prompt=False)
            same.append(body["tokens"] == [x[4] for x in disk if x[0] == name and x[1] == turn][0])
            convs[name] = convs[name] + body["tokens"] + toks(100 + turn * 2 + (name == "B"), 200)
    s2.stop()
    print("matches without cache:", same)
    assert same[0] and same[1]


def test_corrupt_manifest_is_reprocessed(tmp_path):
    disk_folder = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1)
    s.start()
    a = toks(1, 1500)
    b = toks(2, 1500)
    ra = complete(s, a)
    complete(s, b)                     # saves A to e1
    man = os.path.join(disk_folder, "e1", "tgt", "manifest")
    assert os.path.exists(man)
    with open(man, "r+b") as f:
        f.seek(100)
        c = f.read(1)
        f.seek(100)
        f.write(bytes([c[0] ^ 0xff]))
    a2 = a + ra["tokens"] + toks(7, 100)
    r = complete(s, a2)
    log = read_log(s)
    s.stop()
    assert "disk state load: e1 failed" in log
    assert r["timings"]["cache_n"] == 0

    s2 = make_server(tmp_path, cache_ram=1024)
    s2.start()
    complete(s2, a)
    complete(s2, b)
    r2 = complete(s2, a2, cache_prompt=False)
    s2.stop()
    assert r["tokens"] == r2["tokens"]


def test_disk_cap_and_startup_wipe(tmp_path):
    disk_folder = tmp_path / "disk_folder"
    (disk_folder / "e6").mkdir(parents=True)
    (disk_folder / "e6" / ".prompt-cache").write_bytes(b"")          # ours: the marker goes down before any state
    (disk_folder / "e7" / "tgt").mkdir(parents=True)
    (disk_folder / "e7" / "tgt" / "manifest").write_bytes(b"stale")  # a manifest alone is someone else's folder
    (disk_folder / "5.bin").write_bytes(b"stale")

    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_min_mib=1, cache_disk_max_mib=5)
    s.start()
    # the marked e<id> folder is ours and goes; a folder holding only a manifest, and a bare <n>.bin, are not,
    # because the server writes no such folder without its marker
    assert not (disk_folder / "e6").exists()
    assert (disk_folder / "e7" / "tgt" / "manifest").read_bytes() == b"stale"
    assert (disk_folder / "5.bin").read_bytes() == b"stale"

    for i in range(5):
        complete(s, toks(10 + i, 1500))
    log = read_log(s)
    s.stop()

    def du(p):
        return sum(os.stat(f).st_blocks * 512 for f in glob.glob(str(p) + "/**", recursive=True) if os.path.isfile(f))

    print("\n".join(disk_lines(log)))
    assert du(disk_folder) <= 5 * 1024 * 1024
    assert "removing the oldest entry on disk" in log


def test_edited_conversation_truncates_and_appends(tmp_path):
    def run(s):
        a = toks(1, 1500)
        b = toks(2, 1500)
        out = [complete(s, a)["tokens"], complete(s, b)["tokens"]]
        # A is edited at token 1100: e1 is updated in place (truncate+append)
        a_edit = a[:1100] + toks(9, 300)
        out.append(complete(s, a_edit)["tokens"])
        out.append(complete(s, b + out[1] + toks(10, 50))["tokens"])   # saves edited A
        r = complete(s, a_edit + out[2] + toks(11, 50))                 # loads it back
        out.append(r["tokens"])
        return out, r["timings"]["cache_n"]

    s = make_server(tmp_path, cache_disk_dir=str(tmp_path / "disk_folder"), cache_disk_min_mib=1)
    s.start()
    disk, cache_n = run(s)
    log = read_log(s)
    s.stop()
    print("\n".join(disk_lines(log)))
    assert "truncate+append" in log
    assert cache_n >= 1100 + 300

    s2 = make_server(tmp_path, cache_ram=1024)
    s2.start()
    ram, _ = run(s2)
    s2.stop()
    assert disk == ram


def test_shared_prefix_small_and_big_conversations(tmp_path):
    # production pattern: a big and a small conversation share a long system prompt and alternate on one slot.
    # Switching from the small one back to the big one keeps most of the slot (f_keep >= 0.5), but the cache holds a
    # much longer match: it must be used instead of re-processing the big conversation.
    shared = toks(7, 1500)
    convs = {"big": shared + toks(8, 3000), "small": shared + toks(9, 200)}
    s = make_server(tmp_path, cache_disk_dir=str(tmp_path / "disk_folder"), cache_disk_min_mib=1, cache_ram=64)
    s.start()
    res = []
    for turn in range(3):
        for name in ("big", "small"):
            body = complete(s, convs[name])
            res.append((name, turn, len(convs[name]), body["timings"]["cache_n"]))
            convs[name] = convs[name] + body["tokens"] + toks(200 + turn * 2 + (name == "small"), 100)
    log = read_log(s)
    s.stop()
    print("\n".join(disk_lines(log)))
    print(res)
    for name, turn, n_prompt, cache_n in res:
        if turn > 0:
            assert cache_n >= n_prompt - 100 - 16 - 1, (name, turn, n_prompt, cache_n)
    assert "longer match" in log


def complete_any(s, prompt_tokens, id_slot=-1):
    res = s.make_request("POST", "/completion", data={
        "prompt": prompt_tokens, "cache_prompt": True, "id_slot": id_slot,
        "return_tokens": True, "temperature": 0.0, "top_k": 1, "n_predict": 16, "ignore_eos": True,
    })
    assert res.status_code == 200, res.body
    return res.body


def run_multi(s, slots_for_turn):
    """4 conversations (two pairs sharing a long prefix) on several slots; slots_for_turn(turn, i) -> id_slot or -1"""
    shared1, shared2 = toks(31, 800), toks(32, 800)
    convs = [shared1 + toks(41, 2000), shared1 + toks(42, 150), shared2 + toks(43, 1500), shared2 + toks(44, 300)]
    out = []
    for turn in range(3):
        for i in range(len(convs)):
            body = complete_any(s, convs[i], slots_for_turn(turn, i))
            out.append((i, turn, len(convs[i]), body["timings"]["cache_n"], body["tokens"]))
            convs[i] = convs[i] + body["tokens"] + toks(300 + turn * 4 + i, 80)
    return out


@pytest.mark.parametrize("kv_unified", [False, True])
@pytest.mark.parametrize("placement", ["auto", "rotate"])
def test_multi_slot(tmp_path, kv_unified, placement):
    # auto: the server picks slots; rotate: each turn sends every conversation to a different slot than last time, so
    # disk entries saved from one slot are loaded into, extended and saved back from another
    pick = (lambda t, i: -1) if placement == "auto" else (lambda t, i: (i + t) % 4)
    common = dict(n_slots=4, n_ctx=4 * 8192, kv_unified=kv_unified)
    s = make_server(tmp_path, cache_disk_dir=str(tmp_path / "disk_folder"), cache_disk_min_mib=1, cache_ram=1, **common)
    s.start()
    disk = run_multi(s, pick)
    log = read_log(s)
    s.stop()
    lines = disk_lines(log)
    print("\n".join(lines))
    print([x[:4] for x in disk])
    assert "GGML_ASSERT" not in log
    assert any("disk state load" in l for l in lines), "disk path not exercised"

    # reference: no prompt cache across slots at all (every request re-processed from scratch)
    s2 = make_server(tmp_path, cache_ram=0, **common)
    s2.start()
    ref = run_multi(s2, lambda t, i: -1)
    s2.stop()
    # same generations as re-processing everything
    assert [x[4] for x in disk] == [x[4] for x in ref]
    if placement == "rotate":
        # every later turn is restored from the cache, whichever slot it lands on
        for i, turn, n_prompt, cache_n, _ in disk:
            if turn > 0:
                assert cache_n >= n_prompt - 80 - 16 - 1, (i, turn, n_prompt, cache_n)
        if kv_unified:
            # known limitation: a state restored into a fragmented unified cache gets cells out of position order, so
            # incremental saves fall back to full writes (correct, just not incremental)
            assert all(" append, wrote" in l or "full" in l for l in lines if "disk state save" in l)
            assert "no row can be kept" in log or any(" append, wrote" in l for l in lines)
        else:
            assert any(" append, wrote" in l for l in lines), "\n".join(lines)


def test_eviction_does_not_delete_disk_folders(tmp_path):
    # eviction must only ever add to the disk tier: states get spilled into folders, and nothing that is already on
    # disk goes. Checking the set never shrinks is the claim - a count alone would pass for any number that happened
    # to be reached. (This drove eviction with --cache-ram -1, "no RAM budget", until main started rewriting every
    # negative --cache-ram to the RAM left after loading; -1 no longer survives to mean anything, so a small budget
    # drives the evictions instead. The token-limit-only scenario is untestable until that semantic is settled.)
    disk_folder = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1, cache_ram=3, n_ctx=2048)
    s.start()

    seen = set()
    for i in range(4):
        complete(s, toks(200 + i, 1500))
        now = {os.path.basename(p) for p in glob.glob(os.path.join(disk_folder, "e*"))}
        assert seen <= now, f"the token limit deleted {sorted(seen - now)}"
        seen |= now

    log = read_log(s)
    s.stop()

    print("\n".join(disk_lines(log)))
    # anchor both halves: the folders came from eviction rather than from a save at once (--cache-disk-all is off,
    # so there must be none of the latter), and eviction really did leave them behind
    assert seen, "nothing was spilled to disk, so the test proves nothing"
    assert "spilled e" in log, log[-2000:]
    assert "disk state save" not in log


def test_multi_slot_concurrent(tmp_path):
    # 4 conversations in flight at once on 4 slots (unified KV), twice: no errors, and the second round is served from
    # the cache (outputs are not compared: batch composition changes the floating point results)
    from concurrent.futures import ThreadPoolExecutor
    s = make_server(tmp_path, cache_disk_dir=str(tmp_path / "disk_folder"), cache_disk_min_mib=1, cache_ram=1,
                    n_slots=4, n_ctx=4 * 8192, kv_unified=True)
    s.start()
    convs = [toks(51 + i, 1500 + 300 * i) for i in range(4)]
    with ThreadPoolExecutor(4) as ex:
        first = list(ex.map(lambda c: complete_any(s, c), convs))
    # push every slot's state out by running other prompts on all slots
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda i: complete_any(s, toks(90 + i, 1200), i), range(4)))
    nxt = [c + f["tokens"] + toks(70 + i, 50) for i, (c, f) in enumerate(zip(convs, first))]
    with ThreadPoolExecutor(4) as ex:
        second = list(ex.map(lambda c: complete_any(s, c), nxt))
    log = read_log(s)
    s.stop()
    print("\n".join(disk_lines(log)))
    assert "GGML_ASSERT" not in log
    for c, b in zip(nxt, second):
        assert b["timings"]["cache_n"] >= len(c) - 50 - 16 - 1, (len(c), b["timings"]["cache_n"])


# ---- --cache-disk-all: a folder entry also keeps its state in RAM ----

def stray_entries(disk_folder):
    # everything the server writes under --cache-disk-dir is an e<id> folder, plus the lock it holds on the folder
    # set. Anything else at the top level is a second format creeping back in, so this is the shape of the whole
    # tier, not just a check on one filename
    return sorted(n for n in os.listdir(disk_folder)
                  if n != ".lock" and not (n[:1] == "e" and n[1:].isdigit() and os.path.isdir(os.path.join(disk_folder, n))))


def conversation_turns(s, n_turns, cache_prompt=True):
    # returns (prompt, generated tokens, cache_n) for each request, in order
    convs = {"A": toks(1, 1500), "B": toks(2, 1500)}
    out = []
    for turn in range(n_turns):
        for name in ("A", "B"):
            prompt = list(convs[name])
            body = complete(s, prompt, cache_prompt=cache_prompt)
            out.append((prompt, body["tokens"], body["timings"]["cache_n"]))
            convs[name] = prompt + body["tokens"] + toks(100 + turn * 2 + (name == "B"), 200)
    return out


def test_disk_all_first_save_writes_folder_and_ram(tmp_path):
    disk_folder = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1, cache_disk_all=True, cache_ram=1024)
    s.start()
    run = conversation_turns(s, n_turns=3)
    log = read_log(s)
    s.stop()

    lines = disk_lines(log)
    print("\n".join(lines))
    first = log.index("disk state save: e1 full")
    kept = log.index("disk entry e1 also kept in RAM")
    assert first < kept, "the state is taken into RAM after the folder is written"
    # later grows of the same conversation append to its folder
    assert any("disk state save: e1 append, wrote" in l for l in lines), "\n".join(lines)
    # the reload uses RAM, not the folder
    assert "disk entry e1 loaded from RAM, not from its folder" in log
    # nothing was written outside the folder format
    assert stray_entries(disk_folder) == [], os.listdir(disk_folder)
    for _, _, cache_n in run[2:]:
        assert cache_n > 0


@pytest.mark.parametrize("cache_ram", [1, 1024])
def test_disk_all_overflow_drops_copy_keeps_folder(tmp_path, cache_ram):
    # cache_ram=1 (1 MiB): the copy of every folder entry overflows the RAM budget as soon as it is made, so it is
    # dropped right away and every later load comes from the folder
    disk_folder = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1, cache_disk_all=True, cache_ram=cache_ram)
    s.start()
    run = conversation_turns(s, n_turns=3)
    log = read_log(s)
    s.stop()

    lines = disk_lines(log)
    print("\n".join(lines))
    assert stray_entries(disk_folder) == [], os.listdir(disk_folder)
    assert os.path.isdir(os.path.join(disk_folder, "e1"))
    if cache_ram == 1:
        # the copy would overflow the whole budget, so it is never made: the folder alone serves the loads
        assert "no room in the RAM cache for disk entry e1" in log
        assert "also kept in RAM" not in log
        assert "loaded from RAM" not in log
        # the folder stays updatable: later grows still append
        assert any("disk state save: e1 append, wrote" in l for l in lines), "\n".join(lines)
    for _, _, cache_n in run[2:]:
        assert cache_n > 0


RAM_KEPT = re.compile(r"disk entry e(\d+) also kept in RAM \(([0-9.]+) MiB\)")


def entry_ram_sizes(tmp_path):
    # RAM sizes (MiB) of a small and a large folder entry, measured with a budget that holds both
    small, big = toks(1, 1500), toks(2, 6000)
    s = make_server(tmp_path, cache_disk_dir=str(tmp_path / "probe"), cache_disk_min_mib=1, cache_disk_all=True,
                    cache_ram=1024)
    s.start()
    b1 = complete(s, small)
    complete(s, big)
    complete(s, small + b1["tokens"] + toks(100, 200))  # the big entry is saved, and gets its copy, now
    log = read_log(s)
    s.stop()
    sizes = {int(m.group(1)): float(m.group(2)) for m in RAM_KEPT.finditer(log)}
    assert set(sizes) >= {1, 2}, log
    return sizes[1], sizes[2]


def test_oversized_entry_gets_no_room_in_ram_keeps_folder(tmp_path):
    # cache_ram=1: the entry cannot fit the budget, so nothing is taken into RAM (and nothing is evicted for it); the folder
    # is kept and the next load reads it
    disk_folder = str(tmp_path / "disk_folder")
    conv, other = toks(1, 1500), toks(55, 1500)
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1, cache_disk_all=True, cache_ram=1)
    s.start()
    b1 = complete(s, conv)
    complete(s, other)  # the slot moves on: conv is saved as e1
    nxt = conv + b1["tokens"] + toks(100, 200)
    body = complete(s, nxt)
    log = read_log(s)
    s.stop()

    lines = disk_lines(log)
    print("\n".join(lines))
    assert "no room in the RAM cache for disk entry e1" in log
    assert "also kept in RAM" not in log
    assert os.path.isdir(os.path.join(disk_folder, "e1"))
    assert "disk state load: e1 " in log
    assert "loaded from RAM" not in log
    assert body["timings"]["cache_n"] > 0

    ref = make_server(tmp_path, cache_ram=0)
    ref.start()
    assert body["tokens"] == complete(ref, nxt)["tokens"]
    ref.stop()


def test_oversized_entry_does_not_push_out_a_smaller_entry(tmp_path):
    # the small entry fits the budget, the big one does not: saving the big one must not push the small one out of RAM
    small_mib, big_mib = entry_ram_sizes(tmp_path)
    budget = int((small_mib + big_mib) / 2)
    assert small_mib < budget < big_mib, (small_mib, big_mib)

    small, big = toks(1, 1500), toks(2, 6000)
    disk_folder = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1, cache_disk_all=True, cache_ram=budget)
    s.start()
    b1 = complete(s, small)
    complete(s, big)  # saves small as e1 (state kept in RAM)
    body = complete(s, small + b1["tokens"] + toks(100, 200))  # saves big as e2 and tries to take it into RAM
    log = read_log(s)
    s.stop()

    lines = disk_lines(log)
    print("\n".join(lines))
    assert "disk entry e1 also kept in RAM" in log
    assert "no room in the RAM cache for disk entry e2" in log
    assert "left the RAM cache" not in log
    assert "disk entry e1 loaded from RAM, not from its folder" in log
    assert body["timings"]["cache_n"] > 0


def test_entry_that_fits_budget_is_kept_in_ram(tmp_path):
    # an entry well inside the budget: its state is taken into RAM and the next load uses it, no skip
    conv, other = toks(1, 1500), toks(55, 1500)
    disk_folder = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1, cache_disk_all=True, cache_ram=1024)
    s.start()
    b1 = complete(s, conv)
    complete(s, other)
    body = complete(s, conv + b1["tokens"] + toks(100, 200))
    log = read_log(s)
    s.stop()

    assert "disk entry e1 also kept in RAM" in log
    assert "disk entry e1 loaded from RAM, not from its folder" in log
    assert "no room in the RAM cache" not in log
    assert body["timings"]["cache_n"] > 0


def test_disk_all_reload_greedy_matches_no_cache(tmp_path):
    # greedy outputs of turns that reload from RAM (cache_ram=1024) or from the folder alone (cache_ram=1)
    # equal the same prompts run with the prompt cache off
    disk_folder = str(tmp_path / "disk_folder")
    outs = {}
    for cache_ram in (1, 1024):
        s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1, cache_disk_all=True, cache_ram=cache_ram)
        s.start()
        outs[cache_ram] = conversation_turns(s, n_turns=3)
        s.stop()

    s = make_server(tmp_path, cache_ram=0)
    s.start()
    for cache_ram, run in outs.items():
        for i, (prompt, generated, cache_n) in enumerate(run):
            if i < 2:
                continue  # the first turn of each conversation has nothing to reload
            ref = complete(s, prompt, cache_prompt=False)["tokens"]
            assert cache_n > 0, (cache_ram, i)
            assert generated == ref, (cache_ram, i)
    s.stop()
