# Tests for the RAM prompt cache limits and the disk folder:
#   --cache-disk-dir, --cache-disk-max-mib
#
# These need a real model. Point LLAMA_TEST_MODEL at a local GGUF (any small model works; a larger one makes
# eviction happen with fewer requests). Without it the tests are skipped.
# LLAMA_TEST_CACHE_RAM_MIB sets --cache-ram for the disk test (default 1); pick a value smaller than
# one prompt's state so every new prompt evicts the previous one.
import glob
import os
import socket
import tempfile

import pytest
from utils import *

server = None

pytestmark = pytest.mark.skipif(not os.environ.get("LLAMA_TEST_MODEL"),
                                reason="set LLAMA_TEST_MODEL to a local GGUF to run the prompt cache disk tests")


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
    s.n_predict = 4
    s.temperature = 0.0
    s.server_slots = True
    s.n_slots = 1
    s.debug = True
    s.cache_ram = int(os.environ.get("LLAMA_TEST_CACHE_RAM_MIB", "1"))
    # the incremental (append) saves these tests check are the synchronous ones; the default background write writes whole states
    s.cache_disk_sync_save = True
    fd, s.log_path = tempfile.mkstemp(suffix=".log", dir=tmp_path)
    os.close(fd)
    for k, v in kwargs.items():
        setattr(s, k, v)
    return s


def prompt(tag, n_words=300):
    # different first words so prompts do not share a prefix that would be reused
    return f"Document {tag}. " + " ".join(f"item{i} value{(i * 7 + len(tag)) % 97}" for i in range(n_words)) + " Summary:"


def complete(s, text):
    res = s.make_request("POST", "/completion", data={"prompt": text, "cache_prompt": True, "id_slot": 0})
    assert res.status_code == 200
    return res.body["timings"]


def disk_names(disk_folder):
    # the server's own lock on the folder set lives here too, so "nothing on disk" means no e<id> folder
    return sorted(n for n in os.listdir(str(disk_folder)) if n != ".lock")


def read_log(s):
    with open(s.log_path) as f:
        return f.read()


def test_below_min_mib_nothing_reaches_disk(tmp_path):
    # --cache-disk-min-mib is the smallest state that goes to the disk folder. Evicting anything smaller than it
    # drops the entry: nothing is written anywhere, so the tier holds no trace of a prompt it cannot keep.
    # (The disk cap itself is covered with a real cap in test_prompt_cache_disk.py.)
    disk_folder = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1024)
    s.start()

    complete(s, prompt("A"))
    for tag in ("B", "C", "D"):      # each new prompt evicts the one before it
        complete(s, prompt(tag))

    log = read_log(s)
    assert os.path.isdir(disk_folder)
    assert disk_names(disk_folder) == []
    assert "written to disk" not in log
    # this covers the refusal path: the state is larger than --cache-ram and below the folder threshold, so alloc()
    # turns it away instead of admitting it into RAM with nowhere to go
    assert "exceeds cache size limit" in log and "skipping" in log, log[-2000:]

    # the evicted prompt is gone rather than read back, so it is processed again
    timings = complete(s, prompt("A"))
    assert timings["cache_n"] < timings["prompt_n"]


def test_below_min_mib_eviction_drops_rather_than_writes(tmp_path):
    # the other half: --cache-ram here holds two prompts but not a third, so the third evicts the oldest. That one
    # is below --cache-disk-min-mib, so eviction drops it outright - the folder stays empty and no second format
    # appears. This is the case that used to write a flat <n>.bin.
    disk_folder = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1024, cache_ram=3)
    s.start()

    for tag in ("A", "B", "C", "D"):
        complete(s, prompt(tag))

    log = read_log(s)
    s.stop()

    assert "is below --cache-disk-min-mib, dropping the entry" in log, log[-2000:]
    assert disk_names(disk_folder) == [], disk_names(disk_folder)
    assert "written to disk" not in log


def test_no_disk_tier_evicts_without_mentioning_the_disk(tmp_path):
    # with no --cache-disk-dir there is no disk tier at all, so evicting says nothing about a flag the user never
    # set. cache_ram=3 evicts the same way as the test above, so the silence here is not the silence of inaction
    s = make_server(tmp_path, cache_ram=3)
    s.start()

    for tag in ("A", "B", "C", "D"):
        complete(s, prompt(tag))

    log = read_log(s)
    s.stop()

    assert "making room for prompt cache entry" in log, log[-2000:]
    assert "cache-disk-min-mib" not in log
    assert "cache disk" not in log


def test_min_mib_0_sends_everything_to_disk(tmp_path):
    # a threshold of 0 means no threshold, the way --cache-disk-max-mib 0 means no cap and --cache-min-tokens 0
    # means keep all. Naming a folder is what turns the tier on, so every state goes to a folder - including the
    # one the RAM cache evicts here, which is the entry that a real threshold would have dropped instead.
    disk_folder = tmp_path / "disk_folder"
    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_ram=3)   # --cache-disk-min-mib left at its default of 0
    s.start()

    for tag in ("A", "B", "C", "D"):
        complete(s, prompt(tag))

    log = read_log(s)
    s.stop()

    assert "is below --cache-disk-min-mib, dropping the entry" not in log, log[-2000:]
    folders = sorted(p.name for p in disk_folder.iterdir() if p.name != ".lock")
    assert folders, log[-2000:]
    assert all(n.startswith("e") and (disk_folder / n / ".prompt-cache").exists() for n in folders), folders


def test_startup_leaves_what_is_not_the_servers(tmp_path):
    # --cache-disk-dir may point at a folder that holds other things. The server reclaims only its own e<id>
    # folders, and only ones carrying the marker it writes. No *.bin of any name is ever ours to delete, because
    # the server writes none.
    disk_folder = tmp_path / "disk_folder"
    disk_folder.mkdir()
    (disk_folder / "notes.bin").write_bytes(b"mine")
    (disk_folder / "model-00001-of-00002.bin").write_bytes(b"mine")
    (disk_folder / "123.bin").write_bytes(b"mine")     # a number-shaped name is no longer a claim of ownership
    (disk_folder / "e1").mkdir()                       # an e<id> name, but nothing of the server's in it
    (disk_folder / "e1" / "keep.txt").write_bytes(b"mine")
    (disk_folder / "e8").mkdir()
    (disk_folder / "e8" / ".prompt-cache").write_bytes(b"")   # a folder the server made, whose save never finished

    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_min_mib=1)
    s.start()
    # a write-through save takes the next e<id>; the ids of the folders left above must not be reused, or the
    # first save would delete the e1 that is not the server's
    for tag in ("A", "B"):
        complete(s, prompt(tag))
    s.stop()

    assert (disk_folder / "notes.bin").read_bytes() == b"mine"
    assert (disk_folder / "model-00001-of-00002.bin").read_bytes() == b"mine"
    assert (disk_folder / "e1" / "keep.txt").read_bytes() == b"mine"
    assert (disk_folder / "123.bin").read_bytes() == b"mine"
    assert not (disk_folder / "e8").exists()           # only its own marked folder goes
    assert glob.glob(os.path.join(str(disk_folder), "e9")), os.listdir(str(disk_folder))


def test_startup_reclaims_a_folder_from_a_save_that_died(tmp_path):
    # a save killed half way through leaves a folder with the marker and no state in it. Without the marker the
    # server cannot tell it from a user's folder and would leave it for ever, outside --cache-disk-max-mib.
    disk_folder = tmp_path / "disk_folder"
    disk_folder.mkdir()
    (disk_folder / "e4").mkdir()
    (disk_folder / "e4" / ".prompt-cache").write_bytes(b"")
    (disk_folder / "e4" / "tgt").mkdir()
    (disk_folder / "e4" / "tgt" / "s0.bin").write_bytes(b"half a state")
    (disk_folder / "e5").mkdir()                       # no marker, no manifest: not the server's
    (disk_folder / "e5" / "keep.txt").write_bytes(b"mine")

    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_min_mib=1)
    s.start()
    s.stop()

    assert not (disk_folder / "e4").exists(), os.listdir(str(disk_folder))
    assert (disk_folder / "e5" / "keep.txt").read_bytes() == b"mine"


def test_two_servers_never_share_one_folder_set(tmp_path):
    # two processes pointed at the same folder would read the same highest id at startup, so the second would delete
    # the first's live folders and write its own state into the same place. The folder set is taken for the whole run
    # instead, and the process that cannot take it writes nothing there.
    disk_folder = tmp_path / "disk_folder"
    a = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_min_mib=1)
    a.start()
    complete(a, prompt("A"))
    assert "prompt disk cache enabled" in read_log(a)

    (tmp_path / "b").mkdir()
    b = make_server(tmp_path / "b", cache_disk_dir=str(disk_folder), cache_disk_min_mib=1)
    b.start()
    complete(b, prompt("B"))
    b_log = read_log(b)
    b.stop()
    assert "held by another server, writing to disk disabled" in b_log
    assert "disk state save" not in b_log

    # the folder set is free again once the server holding it has gone
    a.stop()
    (tmp_path / "c").mkdir()
    c = make_server(tmp_path / "c", cache_disk_dir=str(disk_folder), cache_disk_min_mib=1)
    c.start()
    complete(c, prompt("A"))
    c_log = read_log(c)
    c.stop()
    assert "held by another server" not in c_log
    assert "prompt disk cache enabled" in c_log


def test_cache_disk_all_warns_without_persist(tmp_path):
    # --cache-disk-all on its own writes folders that the next startup deletes again, so the
    # server says so at startup instead of letting the flag read like --cache-disk-persist
    disk_folder = tmp_path / "disk"
    s = make_server(tmp_path, cache_disk_dir=str(disk_folder), cache_disk_all=True)   # --cache-disk-min-mib at its default 0: every state is worth a folder
    s.start()
    complete(s, prompt("A"))
    complete(s, prompt("B"))   # the save lands in the log after the response returns, so read after one more request
    log = read_log(s)
    s.stop()
    assert ("--cache-disk-all writes every prompt to disk, but without --cache-disk-persist "
            "those folders are deleted at startup") in log
    # the warning is about the next startup, not this one: the flag still writes
    assert "disk state save" in log
