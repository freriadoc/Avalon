# --cache-media-throwaway: a prompt containing media is cached as throwaway - it holds its state in RAM, it is evicted
# before entries that are not throwaway, and it is never written to a folder - until the same media prefix has been seen
# N times. Model + mmproj are downloaded from Hugging Face, as in the mtmd disk tests. Run CPU-only (HIP_VISIBLE_DEVICES=).
import os
import random
import re
import socket
import tempfile

from utils import *

IMG_URL = "https://huggingface.co/ggml-org/tinygemma3-GGUF/resolve/main/test/11_truck.png"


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
    fd, s.log_path = tempfile.mkstemp(suffix=".log", dir=tmp_path)
    os.close(fd)
    for k, v in kwargs.items():
        setattr(s, k, v)
    return s


def text(seed, n_words):
    rng = random.Random(seed)
    words = ["river", "cable", "window", "quartz", "lantern", "harbor", "signal", "meadow", "copper", "garden"]
    return " ".join(rng.choice(words) for _ in range(n_words))


def image_msg(before, after):
    # what comes before the image is part of the media prefix, what comes after is not: the prefix is the part a later
    # request could reuse, and it is what the seen-key is taken over
    return {"role": "user", "content": [
        {"type": "text", "text": before},
        {"type": "image_url", "image_url": {"url": IMG_URL}},
        {"type": "text", "text": after},
    ]}


def chat(s, messages):
    res = s.make_request("POST", "/chat/completions", data={
        "messages": messages, "max_tokens": 8, "temperature": 0.0, "top_k": 1, "cache_prompt": True,
    })
    assert res.status_code == 200, res.body
    return res.body


def answer(body):
    return {"role": "assistant", "content": body["choices"][0]["message"]["content"]}


def cache_n(body):
    return body["timings"]["cache_n"]


def folders(disk_folder):
    # the e<id> folders only: .lock is the server's own lock, not a state
    if not os.path.isdir(disk_folder):
        return []
    return sorted(n for n in os.listdir(disk_folder) if re.fullmatch(r"e\d+", n))


def read_log(s):
    with open(s.log_path) as f:
        return f.read()


def folders_after_text_only(s, disk):
    # the folders that exist must all be from the text prompt: the count is asserted separately, and the media prompt
    # is the one thing that must not appear here
    return folders(disk)


def n_saves(s):
    return read_log(s).count("disk state save")


# one slot saves a prompt when the slot moves on to another one, so every test runs a filler conversation (conv "X")
# between the turns it cares about - the same shape the mtmd disk tests use

# a first sighting is cached in RAM - so the next turn of that conversation hits - but it is never written:
# --cache-disk-all writes a folder for every state it saves, and a throwaway state is the one it must not write
def test_photo_containing_a_text_entry_stays_throwaway(tmp_path):
    # a media prompt that fully contains a kept TEXT entry must not be promoted by that entry: an agreement
    # that covers no media is no agreement. a rendered text turn is the exact token prefix of the next turn
    # (its generation header is the same tokens as the mid-conversation assistant header), so the old
    # "entry fully contained" shortcut handed a conversation's first photo normal caching - and at
    # --cache-disk-all that means an immediate folder
    disk = str(tmp_path / "disk_folder")
    turn1 = [{"role": "user", "content": text(1, 300)}]
    s = make_server(tmp_path, cache_disk_dir=disk, cache_disk_min_mib=1, cache_disk_all=True, cache_media_throwaway=2)
    s.start()
    r1 = chat(s, turn1)
    # a slot only saves its prompt when it moves on to ANOTHER conversation, and a continuation does not
    # move it on - so fillers force the two saves this test needs: turn1's text entry into the cache, and
    # turn2's media prompt onto disk (or not)
    chat(s, [{"role": "user", "content": text(2, 300)}])  # filler X: saves turn1's text entry
    log = read_log(s)
    assert len(folders(disk)) == 1, log                   # anchor: exactly the text conversation's folder exists
    turn2 = turn1 + [answer(r1), image_msg("and here is a photo", "")]
    chat(s, turn2)                                        # back to conv1 with a photo: loads the text entry, slot holds the media prompt
    chat(s, [{"role": "user", "content": text(3, 300)}])  # filler Y: saves turn2's prompt - throwaway after the fix, normal before
    log = read_log(s)
    s.stop()
    # the promoted case is invisible to a plain folder count: the promoted media save APPENDS to the text
    # entry's folder (same id). the saves betray themselves by token length: the text prompts are ~316 tokens,
    # the media prompt ~598
    saved = [int(n) for n in re.findall(r"disk state save: e\d+ [a-z+]+, wrote [0-9.]+ MiB of [0-9.]+ MiB, \d+ ms \((\d+) tokens", log)]
    assert len(folders(disk)) == 2, "turn1's and filler X's folders, nothing more: " + log[-3000:]
    assert len(saved) == 2 and all(n < 400 for n in saved), ("only the two text prompts may be saved, the photo is a first sighting: " + str(saved) + "\n" + log[-3000:])


def test_first_sighting_is_cached_but_gets_no_folder(tmp_path):
    disk = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk, cache_disk_min_mib=1, cache_disk_all=True,
                    cache_media_throwaway=2, cache_ram=64)
    s.start()

    # one media prompt and one text prompt, alternating so the slot saves both: the text one earns a folder, the
    # media one must not - the same server, the same size, the only difference being the media
    conv_media = [[image_msg(text(20 + i, 300), "what is in this picture? %d" % i)] for i in range(3)]
    conv_text = [{"role": "user", "content": text(1, 300)}]
    conv_x = conv_text
    for i in range(3):
        chat(s, conv_media[i])
        chat(s, conv_text)

    log = read_log(s)
    assert n_saves(s) >= 1, ("the text prompt must still reach disk, or the test proves nothing\n" + log)
    assert folders(disk) == folders_after_text_only(s, disk), log
    assert len(folders(disk)) == 1, ("exactly the text prompt may have a folder\n" + log)

    # the state is in RAM all the same, so the conversation that follows a throwaway prompt hits instead of
    # re-processing it - which is the whole difference between this and not caching media at all. the second turn of a
    # media conversation is its second sighting, so this asks for the hit on the save that happens while the entry is
    # still throwaway: the request that follows a switch back to it
    conv_a = [image_msg(text(9, 300), "what is in this picture? 9")]
    a1 = chat(s, conv_a)
    chat(s, conv_x)
    conv_a += [answer(a1), {"role": "user", "content": text(8, 30)}]
    a2 = chat(s, conv_a)
    assert cache_n(a2) > 100, ("a throwaway entry must still be hit by the next turn\n" + read_log(s))


# the same media prefix seen again is a continuing conversation, so it is promoted and - under --cache-disk-all - gets
# its folder on the save that follows
def test_second_sighting_of_the_same_media_gets_a_folder(tmp_path):
    disk = str(tmp_path / "disk_folder")
    # 128 MiB: nothing here is evicted, so every save in the log belongs to one of the prompts below and not to
    # pressure somewhere else
    s = make_server(tmp_path, cache_disk_dir=disk, cache_disk_min_mib=1, cache_disk_all=True,
                    cache_media_throwaway=2, cache_ram=128)
    s.start()

    # a prompt is saved when the slot moves on to another one. the switchers are fresh media prompts, each a first
    # sighting itself, so they can never account for a save of their own
    conv_a = [image_msg(text(2, 300), "what is in this picture?")]

    a1 = chat(s, conv_a)
    chat(s, [image_msg(text(91, 300), "a first switcher")])

    assert n_saves(s) == 0, ("a first sighting must not be written\n" + read_log(s))
    assert folders(disk) == [], ("a first sighting must not create a folder\n" + read_log(s))

    conv_a += [answer(a1), {"role": "user", "content": text(3, 30)}]
    a2 = chat(s, conv_a)
    assert cache_n(a2) > 100, ("the second turn must still hit the throwaway state in RAM\n" + read_log(s))

    chat(s, [image_msg(text(92, 300), "a second switcher")])   # the slot moves on: A is saved here, promoted
    chat(s, [image_msg(text(93, 300), "a third switcher")])    # the write itself lands while that task runs

    log = read_log(s)
    saved = [int(n) for n in re.findall(r"disk state save: e\d+ [a-z+]+, wrote [0-9.]+ MiB of [0-9.]+ MiB, \d+ ms \((\d+) tokens", log)]
    assert len(saved) == 1, ("the second sighting is cached normally: exactly one save, A's\n" + log)
    assert saved[0] >= 500, ("the one save must be the media prompt, not a switcher\n" + log)
    assert len(folders(disk)) == 1, ("the promoted entry must have a folder of its own\n" + log)


# RAM pressure takes the throwaway entry first, even when the text entry was made before it
def test_media_entry_is_evicted_before_text(tmp_path):
    disk = str(tmp_path / "disk_folder")
    # each save costs ~25 MiB with its checkpoints, so two text entries and one media entry do not fit in 64 MiB,
    # while any one of them fits on its own (an entry over the RAM limit would go straight to a folder)
    s = make_server(tmp_path, cache_disk_dir=disk, cache_disk_min_mib=1, cache_ram=64, cache_media_throwaway=2)
    s.start()

    conv_text = [{"role": "user", "content": text(3, 700)}]
    t1 = chat(s, conv_text)               # the text entry is made first
    conv_media = [image_msg(text(4, 300), "describe this")]
    m1 = chat(s, conv_media)              # the media entry is made second (throwaway)

    conv_other = [{"role": "user", "content": text(5, 700)}]
    chat(s, conv_other)
    chat(s, [{"role": "user", "content": text(6, 40)}])   # the slot moves on: conv_other is saved here, and all
                                                          # three states do not fit, so one of them has to go

    log = read_log(s)
    assert "throwaway prompt state" in log and "dropping the entry" in log, log
    assert folders(disk) == [], ("a throwaway entry must never be spilled\n" + log)

    chat(s, conv_text + [answer(t1), {"role": "user", "content": text(6, 30)}])
    again = chat(s, conv_text + [answer(t1), {"role": "user", "content": text(6, 30)}])
    assert cache_n(again) > 100, ("the text entry made before the media entry must survive\n" + read_log(s))


# RAM pressure takes the throwaway entry first with no disk tier too - without a folder set there is nothing to
# spill, but the entry that is never written must still be the one that goes, not the oldest text entry

def test_media_entry_is_evicted_first_without_a_disk_tier(tmp_path):
    # no cache_disk_dir at all: this is the --cache-media-throwaway promise without any disk tier behind it
    s = make_server(tmp_path, cache_media_throwaway=2, cache_ram=64)
    s.start()

    conv_text = [{"role": "user", "content": text(3, 700)}]
    t1 = chat(s, conv_text)               # the text entry is made first
    conv_media = [image_msg(text(4, 300), "describe this")]
    chat(s, conv_media)                   # the media entry is made second (throwaway)

    conv_other = [{"role": "user", "content": text(5, 700)}]
    chat(s, conv_other)
    chat(s, [{"role": "user", "content": text(6, 40)}])   # the slot moves on: conv_other is saved here, and all
                                                          # three states do not fit, so one of them has to go

    log = read_log(s)
    assert "throwaway prompt state" in log and "dropping the entry" in log, log

    chat(s, conv_text + [answer(t1), {"role": "user", "content": text(6, 30)}])
    again = chat(s, conv_text + [answer(t1), {"role": "user", "content": text(6, 30)}])
    assert cache_n(again) > 100, ("the text entry made before the media entry must survive\n" + read_log(s))


# a re-save is not a sighting: the same prompt is saved again when the slot moves on later, and an idle slot is
# saved again when another task starts. Seen N times means N distinct prompts, so a snapshot that only ever comes
# back as itself - or as a longer turn of itself, which is the next test - must not be promoted by those passes

def test_repeats_of_the_same_prompt_are_not_new_sightings(tmp_path):
    disk = str(tmp_path / "disk_folder")
    # N=3 so a single false sighting is not enough to promote, and --cache-disk-all makes any promotion show
    # up at once as a save and a folder when a same-prefix prompt is finally saved
    s = make_server(tmp_path, cache_disk_dir=disk, cache_disk_min_mib=1, cache_disk_all=True,
                    cache_media_throwaway=3, cache_ram=128)
    s.start()

    conv_m = [image_msg(text(21, 300), "what is in this picture?")]
    chat(s, conv_m)                                  # the one sighting of this prefix
    chat(s, [image_msg(text(91, 300), "switcher one")])     # the snapshot is saved here (sighting 1)
    chat(s, conv_m)                                  # the same prompt again - the cache holds it, this is not
                                                     # a second sighting
    chat(s, [image_msg(text(92, 300), "switcher two")])     # the snapshot is saved again here - still not a
                                                           # new sighting, it is the same prompt
    # same image, different trailing text: same media prefix, so this is the second distinct sighting of it -
    # under N=3 it must still be throwaway, and it is the one save that would earn a folder if the count were wrong
    chat(s, [image_msg(text(21, 300), "anything else interesting?")])
    chat(s, [image_msg(text(93, 300), "switcher three")])   # the last prompt is saved here

    log = read_log(s)
    assert n_saves(s) == 0, ("no prompt here has been seen 3 distinct times, so nothing may be written\n" + log)
    assert folders(disk) == [], ("the prefix was seen twice, under N=3 it stays throwaway\n" + log)


# a conversation that has been promoted - its folder exists - and then gets a new image in a later turn: its media
# prefix is new, but it grows out of an entry the cache keeps, so the save is a normal one and the conversation
# keeps a folder instead of being demoted to a throwaway RAM entry

def test_new_image_in_a_promoted_conversation_keeps_its_folder(tmp_path):
    disk = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk, cache_disk_min_mib=1, cache_disk_all=True,
                    cache_media_throwaway=2, cache_ram=128)
    s.start()

    conv_a = [image_msg(text(2, 300), "what is in this picture?")]
    a1 = chat(s, conv_a)
    chat(s, [image_msg(text(91, 300), "switcher one")])   # turn 1 is saved here: first sighting, throwaway
    assert folders(disk) == [], read_log(s)

    conv_a += [answer(a1), {"role": "user", "content": text(3, 30)}]
    a2 = chat(s, conv_a)
    chat(s, [image_msg(text(92, 300), "switcher two")])   # turn 2 is saved here: second sighting, promoted
    assert len(folders(disk)) == 1, ("the promoted conversation must have a folder\n" + read_log(s))

    conv_a += [answer(a2), image_msg(text(7, 200), "and this new photo?")]
    a3 = chat(s, conv_a)                                  # a new image mid-conversation: a new media prefix
    assert cache_n(a3) > 100, ("the promoted state must still be hit\n" + read_log(s))
    chat(s, [image_msg(text(93, 300), "switcher three")])  # turn 3 is saved here

    log = read_log(s)
    assert len(folders(disk)) == 1, ("the conversation keeps exactly one folder, not none and not two\n" + log)
    saved = [int(n) for n in re.findall(r"disk state save: e\d+ [a-z+]+, wrote [0-9.]+ MiB of [0-9.]+ MiB, \d+ ms \((\d+) tokens", log)]
    assert len(saved) == 2, ("turn 2 and turn 3 are both written as normal saves\n" + log)
    assert saved[1] >= 700, ("the second write must be the extended conversation, not a switcher\n" + log)


# a fork of a promoted conversation - the same photo and the same opening text, a different question, and a second
# photo (the prefix runs to the last chunk, so the prefix is new) - does not continue that conversation: the old
# entry's tokens past its image no longer agree, and it must stay throwaway

def test_fork_from_a_kept_entry_with_a_new_photo_stays_throwaway(tmp_path):
    disk = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk, cache_disk_min_mib=1, cache_disk_all=True,
                    cache_media_throwaway=2, cache_ram=128)
    s.start()

    conv_a = [image_msg(text(2, 300), "what is in this picture?")]
    a1 = chat(s, conv_a)
    chat(s, [image_msg(text(91, 300), "switcher one")])
    conv_a += [answer(a1), {"role": "user", "content": text(3, 30)}]
    a2 = chat(s, conv_a)
    chat(s, [image_msg(text(92, 300), "switcher two")])   # turn 2 is saved here: promoted, one folder
    assert len(folders(disk)) == 1, read_log(s)
    assert n_saves(s) == 1, read_log(s)

    conv_f = [{"role": "user", "content": [
        {"type": "text", "text": text(2, 300)},
        {"type": "image_url", "image_url": {"url": IMG_URL}},
        {"type": "text", "text": "a different question altogether"},
        {"type": "image_url", "image_url": {"url": IMG_URL}},
    ]}]
    chat(s, conv_f)
    chat(s, [image_msg(text(93, 300), "switcher three")])  # the fork is saved here

    log = read_log(s)
    assert n_saves(s) == 1, ("only the promoted turn of the conversation has been written\n" + log)
    assert len(folders(disk)) == 1, ("the fork must not create a folder\n" + log)


# a run of distinct camera prompts - every one a first sighting - driven through the RAM cache: none of them may reach
# disk, and none of them may be spilled when the cache needs their room
def test_media_entries_never_reach_a_folder(tmp_path):
    disk = str(tmp_path / "disk_folder")
    s = make_server(tmp_path, cache_disk_dir=disk, cache_disk_min_mib=1, cache_media_throwaway=2, cache_ram=24)
    s.start()

    # media conversations only, each with its own prefix, so nothing here is a text entry that is allowed a folder
    for i in range(6):
        chat(s, [image_msg(text(10 + i, 300), "what is this? %d" % i)])
        chat(s, [image_msg(text(70 + i, 300), "and this? %d" % i)])   # a different prefix, still a first sighting

    assert folders(disk) == [], ("no throwaway state may create a folder\n" + read_log(s))
    log = read_log(s)
    assert "spilled e" not in log, log
    assert "throwaway prompt state" in log, log
