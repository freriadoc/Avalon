# --cache-disk-persist with media prompts (an image in the conversation), and the shutdown flush of the last exchange.
# Uses the tinygemma3 preset (model + mmproj, downloaded by the harness). Images are generated here as PNG data URIs,
# so the only download is the model. Run CPU-only (HIP_VISIBLE_DEVICES=).
import base64
import glob
import json
import os
import random
import socket
import struct
import subprocess
import tempfile
import time
import zlib

import pytest
from utils import *


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_server(tmp_path, **kwargs):
    s = ServerPreset.tinygemma3()
    s.offline = False
    s.server_port = free_port()
    s.n_ctx = 4096
    s.n_batch = 512
    s.n_slots = 1
    s.n_predict = 8
    s.temperature = 0.0
    s.debug = True
    s.cache_ram = 1
    # the incremental (append) saves these tests check are the synchronous ones; the default background write writes whole states
    s.cache_disk_sync_save = True
    s.cache_disk_dir = str(tmp_path / "disk_folder")
    s.cache_disk_min_mib = 1
    fd, s.log_path = tempfile.mkstemp(suffix=".log", dir=tmp_path)
    os.close(fd)
    for k, v in kwargs.items():
        setattr(s, k, v)
    return s


def persist_server(tmp_path, **kwargs):
    return make_server(tmp_path, cache_disk_persist=True, **kwargs)


def text(seed, n_words):
    rng = random.Random(seed)
    words = ["river", "cable", "window", "quartz", "lantern", "harbor", "signal", "meadow", "copper", "garden"]
    return " ".join(rng.choice(words) for _ in range(n_words))


def png_data_uri(seed, size=96):
    # a different gradient per seed: different bytes, so a different media id
    rows = bytearray()
    for y in range(size):
        rows.append(0)
        for x in range(size):
            rows += bytes(((x * 3 + seed * 40) % 256, (y * 5 + seed * 90) % 256, (x * y + seed * 17) % 256))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(rows)))
           + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def image_conv(seed):
    # the same text before the image in every conversation: the image sits at the same prompt index
    return [{"role": "user", "content": [
        {"type": "text", "text": text(3, 300) + " What is in the image?"},
        {"type": "image_url", "image_url": {"url": png_data_uri(seed)}},
    ]}]


def asst(body):
    return {"role": "assistant", "content": body["choices"][0]["message"]["content"]}


def chat(s, messages):
    res = s.make_request("POST", "/chat/completions", data={
        "messages": messages, "max_tokens": 8, "temperature": 0.0, "top_k": 1, "cache_prompt": True,
    })
    assert res.status_code == 200, res.body
    return res.body


def read_log(s):
    with open(s.log_path) as f:
        return f.read()


def wait_disk_saves(s, n, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if read_log(s).count("disk state save") >= n:
            return
        time.sleep(0.01)
    raise AssertionError("timed out waiting for %d disk saves\n%s" % (n, read_log(s)[-2000:]))


# the tests that need the shutdown flush stop the server with terminate(): SIGTERM on POSIX, TerminateProcess on
# Windows, which kills the process before any flush (the server catches only Ctrl+C there)
needs_shutdown_flush = pytest.mark.skipif(os.name == "nt", reason="terminate() gives the server no shutdown flush on Windows")


def stop_graceful(s, timeout=120):
    # SIGTERM and wait for the process to exit by itself (the shutdown flush runs before that)
    proc = s.process
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
        raise AssertionError("server did not exit within %d s after SIGTERM" % timeout)
    s.process = None
    s.stop()


def disk_dir(tmp_path):
    return str(tmp_path / "disk_folder")


def meta_files(disk_folder):
    return sorted(glob.glob(os.path.join(disk_folder, "e*", "meta.json")))


def cache_ok(body, slack=120):
    return body["timings"]["cache_n"] >= body["usage"]["prompt_tokens"] - slack


def test_media_folder_is_adopted_and_reused_after_restart(tmp_path):
    disk_folder = str(tmp_path / "disk_folder")
    conv = image_conv(1)
    other = [{"role": "user", "content": text(2, 900)}]

    # reference: no prompt cache at all
    ref = make_server(tmp_path, cache_ram=0, cache_disk_dir=None, cache_disk_min_mib=None)
    ref.start()
    r1 = chat(ref, conv)
    conv2 = conv + [asst(r1), {"role": "user", "content": text(13, 60)}]
    ref2 = chat(ref, conv2)
    conv3 = conv2 + [asst(ref2), {"role": "user", "content": text(14, 20)}]
    ref3 = chat(ref, conv3)
    ref.stop()

    # first process: the image conversation, then another one, so the image state is saved to its folder
    a = persist_server(tmp_path)
    a.start()
    chat(a, conv)
    chat(a, other)
    wait_disk_saves(a, 2)
    a.stop()
    folders_before = meta_files(disk_folder)
    assert len(folders_before) >= 1, os.listdir(disk_folder)

    # second process: the image folder must be adopted at startup, not deleted
    b = persist_server(tmp_path)
    b.start()
    body2 = chat(b, conv2)
    body3 = chat(b, conv3)
    chat(b, other)  # another conversation: the slot's state (conv3) is saved into the adopted folder, incrementally
    log = read_log(b)
    b.stop()

    lines = [l for l in log.splitlines() if "disk state" in l or "prompt disk_folder" in l]
    print("\n".join(lines))
    assert "GGML_ASSERT" not in log
    assert "deleted" not in log, "\n".join(l for l in lines if "deleted" in l)
    assert "not adopted" not in log
    assert log.count("prompt cache disk: adopted e") == len(folders_before), "\n".join(lines)
    assert "disk state load: e" in log, "\n".join(lines)
    assert cache_ok(body2), (body2["timings"], body2["usage"])
    assert body2["choices"][0]["message"]["content"] == ref2["choices"][0]["message"]["content"]
    assert body3["choices"][0]["message"]["content"] == ref3["choices"][0]["message"]["content"]
    assert any(" append, wrote" in l for l in lines), "\n".join(lines)
    assert not any(" full, wrote" in l for l in lines if "disk state save" in l and "e1 " in l), "\n".join(lines)


def test_two_images_at_same_index_are_not_mixed_after_restart(tmp_path):
    conv_a, conv_b = image_conv(1), image_conv(2)
    other = [{"role": "user", "content": text(2, 900)}]

    ref = make_server(tmp_path, cache_ram=0, cache_disk_dir=None, cache_disk_min_mib=None)
    ref.start()
    ra1 = chat(ref, conv_a)
    ra2 = conv_a + [asst(ra1), {"role": "user", "content": text(13, 60)}]
    refa = chat(ref, ra2)
    rb1 = chat(ref, conv_b)
    rb2 = conv_b + [asst(rb1), {"role": "user", "content": text(14, 60)}]
    refb = chat(ref, rb2)
    ref.stop()

    def sequence(s):
        chat(s, conv_a)
        chat(s, other)     # saves the image A state
        chat(s, conv_b)
        chat(s, other)     # saves the image B state

    # control: the same requests in one process, no restart (--cache-disk-persist off)
    live = make_server(tmp_path, cache_disk_dir=str(tmp_path / "live"))
    live.start()
    sequence(live)
    live_b = chat(live, rb2)
    live_a = chat(live, ra2)
    live.stop()

    a = persist_server(tmp_path)
    a.start()
    sequence(a)
    a.stop()
    assert len(meta_files(disk_dir(tmp_path))) >= 2, os.listdir(disk_dir(tmp_path))

    b = persist_server(tmp_path)
    b.start()
    body_b = chat(b, rb2)
    body_a = chat(b, ra2)
    log = read_log(b)
    b.stop()

    print("live cache_n b/a:", live_b["timings"]["cache_n"], live_a["timings"]["cache_n"],
          "restart cache_n b/a:", body_b["timings"]["cache_n"], body_a["timings"]["cache_n"])
    assert "GGML_ASSERT" not in log
    assert "deleted" not in log, "\n".join(l for l in log.splitlines() if "deleted" in l)
    assert body_b["choices"][0]["message"]["content"] == refb["choices"][0]["message"]["content"]
    assert body_a["choices"][0]["message"]["content"] == refa["choices"][0]["message"]["content"]
    # the adopted folders must reuse as much as the live server did
    assert body_b["timings"]["cache_n"] >= live_b["timings"]["cache_n"] - 16, (body_b["timings"], live_b["timings"])
    assert body_a["timings"]["cache_n"] >= live_a["timings"]["cache_n"] - 16, (body_a["timings"], live_a["timings"])


@needs_shutdown_flush
def test_shutdown_flush_saves_the_last_exchange(tmp_path):
    disk_folder = str(tmp_path / "disk_folder")
    turn1 = [{"role": "user", "content": text(1, 400)}]

    # cache_ram 64: both turns fit in RAM, so only the shutdown spill can put them in a folder
    # (with the RAM-cache default of 1 the flush above would write the folder on its own)
    a = persist_server(tmp_path, cache_ram=64)
    a.start()
    r1 = chat(a, turn1)
    turn2 = turn1 + [asst(r1), {"role": "user", "content": text(2, 400)}]
    r2 = chat(a, turn2)
    # no further request: the exchange of turn2 is only in the slot until the shutdown flush saves it
    stop_graceful(a)
    log_a = read_log(a)
    print("\n".join(l for l in log_a.splitlines() if "flush" in l or "disk state" in l))
    assert "flushed" in log_a, log_a[-2000:]

    turn3 = turn2 + [asst(r2), {"role": "user", "content": text(3, 20)}]
    b = persist_server(tmp_path)
    b.start()
    body = chat(b, turn3)
    log = read_log(b)
    b.stop()

    print("\n".join(l for l in log.splitlines() if "disk state" in l or "prompt disk_folder" in l))
    assert "disk state load: e" in log, "\n".join(l for l in log.splitlines() if "prompt disk_folder" in l)
    assert cache_ok(body, slack=120), (body["timings"], body["usage"])


@needs_shutdown_flush
def test_shutdown_while_sleeping_flushes_and_exits_clean(tmp_path):
    # sleeping mode destroys the context but leaves the slots their prompts. the shutdown flush must skip the
    # slot saves then (prompt_save needs a live context), still hand the RAM entries to the spill path, and
    # above all must not crash the exit. before the guard, stopping a sleeping server dereferenced the null
    # context, died there, and flushed nothing
    disk_folder = disk_dir(tmp_path)
    # --slots: the crash the guard prevents lives in the idle-slot saves a sleeping server must not attempt
    s = persist_server(tmp_path, cache_ram=64, sleep_idle_seconds=2, server_slots=True)
    s.start()
    chat(s, [{"role": "user", "content": text(1, 400)}])
    # a second conversation pushes the first out of the slot into the RAM prompt cache: that entry, not the
    # slot's own prompt (which no flush can save without a live context), is what the spill path hands to disk
    chat(s, [{"role": "user", "content": text(2, 400)}])
    deadline = time.time() + 30
    log = ""
    while time.time() < deadline:
        log = read_log(s)
        if "entering sleeping state" in log:
            break
        time.sleep(0.5)
    assert "entering sleeping state" in log, log[-2000:]
    time.sleep(3)   # let the sleep transition settle: terminating mid-transition is a different race

    s.process.terminate()
    rc = s.process.wait(timeout=120)
    log = read_log(s)
    s.process = None
    s.stop()

    assert rc == 0, rc
    assert "flushed" in log, log[-2000:]
    assert meta_files(disk_folder), "the RAM entry should have reached a folder through the spill path"


def test_flag_off_media_folders_are_not_persisted(tmp_path):
    # parity: without --cache-disk-persist nothing is written as a side-car and nothing is adopted
    disk_folder = str(tmp_path / "disk_folder")
    a = make_server(tmp_path)
    a.start()
    chat(a, image_conv(1))
    chat(a, [{"role": "user", "content": text(2, 900)}])
    log_a = read_log(a)
    a.stop()
    assert meta_files(disk_folder) == []
    assert "prompt cache disk: adopted" not in log_a

    b = make_server(tmp_path)
    b.start()
    chat(b, image_conv(1))
    log_b = read_log(b)
    b.stop()
    assert "prompt cache disk: adopted" not in log_b
    assert "disk state load" not in log_b
    assert meta_files(disk_folder) == []


def test_a_folder_that_is_not_ours_is_never_deleted(tmp_path):
    # --cache-disk-dir may point at a directory that holds other things. A meta.json is not proof that this code made
    # the folder, so one that fails a check is left alone unless the marker (or a manifest) says it is ours. Both
    # halves are asserted here: the guard must not turn into "never delete anything".
    disk_folder = str(tmp_path / "disk_folder")
    os.makedirs(disk_folder, exist_ok=True)

    # an e<id> folder that is not the server's, holding a side-car that cannot match this build
    other = os.path.join(disk_folder, "e7")
    os.makedirs(other)
    with open(os.path.join(other, "meta.json"), "w") as f:
        f.write('{"fingerprint": {"build": "not this build"}, "tokens": []}')
    with open(os.path.join(other, "keep.txt"), "w") as f:
        f.write("mine")

    # one that is ours - it has the marker - but whose side-car does not match: that one still goes
    mine = os.path.join(disk_folder, "e8")
    os.makedirs(mine)
    open(os.path.join(mine, ".prompt-cache"), "w").close()
    with open(os.path.join(mine, "meta.json"), "w") as f:
        f.write('{"fingerprint": {"build": "not this build"}, "tokens": []}')

    s = persist_server(tmp_path)
    s.start()
    s.stop()

    assert os.path.isdir(other), "a folder this code did not make was deleted"
    with open(os.path.join(other, "keep.txt")) as f:
        assert f.read() == "mine"
    assert "left alone" in read_log(s), read_log(s)[-2000:]
    assert not os.path.exists(mine), "our own folder with a stale side-car was kept"


@needs_shutdown_flush
def test_restart_refuses_a_folder_from_another_cache_shape(tmp_path):
    # swa_full forces the sliding window to 0 to simulate a non-SWA model, so it changes the shape of the KV cache
    # the state rows were written for. A folder saved without it must not be adopted by a run started with it.
    disk_folder = str(tmp_path / "disk_folder")

    a = persist_server(tmp_path)
    a.start()
    chat(a, [{"role": "user", "content": text(1, 400)}])
    a.stop()
    assert meta_files(disk_folder), "no folder was written to test against"

    b = persist_server(tmp_path, swa_full=True)
    b.start()
    log = read_log(b)
    b.stop()

    if "swa_full is not supported by this model" in log:
        pytest.skip("this model has no sliding window, so --swa-full is cleared before the fingerprint is built")  # ty: ignore[too-many-positional-arguments]
    assert "not adopted (settings differ: swa_full)" in log, log[-2000:]
    assert "disk state load" not in log, "a folder of the wrong cache shape was loaded"


@needs_shutdown_flush
def test_restart_refuses_a_folder_with_another_meta_version(tmp_path):
    # meta.json carries a format version of its own: a folder written by another version of the side-car format
    # must not be adopted even when every setting in its fingerprint matches
    disk_folder = str(tmp_path / "disk_folder")

    a = persist_server(tmp_path)
    a.start()
    chat(a, [{"role": "user", "content": text(1, 400)}])
    a.stop()
    metas = meta_files(disk_folder)
    assert metas, "no folder was written to test against"

    with open(metas[0]) as f:
        meta = json.load(f)
    assert meta["v"] == 1
    meta["v"] = 2
    with open(metas[0], "w") as f:
        json.dump(meta, f)

    b = persist_server(tmp_path)
    b.start()
    log = read_log(b)
    b.stop()

    assert "not adopted (meta version 2)" in log, log[-2000:]
    assert "disk state load" not in log, "a folder of another meta version was loaded"
