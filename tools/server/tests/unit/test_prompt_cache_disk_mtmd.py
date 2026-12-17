# Disk prompt states with a multimodal projector loaded (--mmproj), as in production: every prompt is an mtmd prompt,
# even text-only ones. Regression test for GGML_ASSERT(!has_mtmd) in server_tokens::get_tokens() on the save path.
# Downloads ggml-org/tinygemma3-GGUF (model + mmproj) from Hugging Face. Run CPU-only (HIP_VISIBLE_DEVICES=).
import glob
import random
import re
import socket
import tempfile

import pytest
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
    # the incremental (append) saves these tests check are the synchronous ones; the default background write writes whole states
    s.cache_disk_sync_save = True
    fd, s.log_path = tempfile.mkstemp(suffix=".log", dir=tmp_path)
    os.close(fd)
    for k, v in kwargs.items():
        setattr(s, k, v)
    return s


def text(seed, n_words):
    rng = random.Random(seed)
    words = ["river", "cable", "window", "quartz", "lantern", "harbor", "signal", "meadow", "copper", "garden"]
    return " ".join(rng.choice(words) for _ in range(n_words))


def chat(s, messages):
    res = s.make_request("POST", "/chat/completions", data={
        "messages": messages, "max_tokens": 8, "temperature": 0.0, "top_k": 1, "cache_prompt": True,
    })
    assert res.status_code == 200, res.body
    return res.body


def read_log(s):
    with open(s.log_path) as f:
        return f.read()


def test_mmproj_text_and_image_prompts_on_disk(tmp_path):
    s = make_server(tmp_path, cache_disk_dir=str(tmp_path / "disk_folder"), cache_disk_min_mib=1)
    s.start()

    convs = {"A": [{"role": "user", "content": text(1, 900)}],
             "B": [{"role": "user", "content": text(2, 900)}]}
    replies = []
    for turn in range(3):
        for name in ("A", "B"):
            body = chat(s, convs[name])
            reply = body["choices"][0]["message"]["content"]
            replies.append((name, turn, body["usage"]["prompt_tokens"], body["timings"]["cache_n"]))
            convs[name] += [{"role": "assistant", "content": reply},
                            {"role": "user", "content": text(10 + turn * 2 + (name == "B"), 60)}]

    # a prompt with an image, then a follow-up turn: the second save of its folder must be incremental
    conv_img = [{"role": "user", "content": [
        {"type": "text", "text": text(3, 400) + " What is in the image?"},
        {"type": "image_url", "image_url": {"url": IMG_URL}},
    ]}]
    body = chat(s, conv_img)
    conv_img += [{"role": "assistant", "content": body["choices"][0]["message"]["content"]},
                 {"role": "user", "content": text(20, 60)}]
    chat(s, convs["B"])  # moves the image state to its own folder
    body = chat(s, conv_img)
    n_img_lines = len([l for l in read_log(s).splitlines() if "disk state" in l])
    # and the text conversations still work afterwards (this saves the grown image state into its folder)
    body = chat(s, convs["A"])
    img_lines = [l for l in read_log(s).splitlines() if "disk state" in l][n_img_lines:]
    replies.append(("A", 3, body["usage"]["prompt_tokens"], body["timings"]["cache_n"]))

    log = read_log(s)
    s.stop()

    lines = [l for l in log.splitlines() if "disk state" in l]
    print("\n".join(lines))
    print(replies)
    assert "GGML_ASSERT" not in log
    saves = [l for l in lines if "disk state save" in l]
    assert len(saves) >= 4, "disk path not exercised (state below --cache-disk-min-mib?)"
    assert any(" append, wrote" in l for l in saves), "\n".join(saves)
    assert not any("no tokens to compare" in l for l in log.splitlines()), log
    assert any(" append, wrote" in l for l in img_lines), "\n".join(img_lines)
    for name, turn, n_prompt, cache_n in replies:
        if 0 < turn < 3:
            assert cache_n >= n_prompt - 120, (name, turn, n_prompt, cache_n)


def persist_mmproj_server(tmp_path, disk_folder, **kwargs):
    return make_server(tmp_path, cache_disk_dir=disk_folder, cache_disk_min_mib=1, cache_disk_persist=True, **kwargs)


@pytest.mark.parametrize("disk_all", [False, True])
def test_restart_with_mmproj_text_reuse_then_image(tmp_path, disk_all):
    # production: an mmproj is loaded, so every prompt is an mtmd prompt. A folder adopted after a restart must be an
    # mtmd prompt too, or the next image turn aborts in pre_decode (GGML_ASSERT(has_mtmd))
    extra = dict(cache_disk_all=True, cache_ram=1024) if disk_all else {}
    disk_folder = str(tmp_path / "disk_folder")

    def image_conv():
        return [{"role": "user", "content": [
            {"type": "text", "text": text(3, 300) + " What is in the image?"},
            {"type": "image_url", "image_url": {"url": IMG_URL}},
        ]}]

    # reference: the same requests with no prompt cache at all
    ref = make_server(tmp_path, cache_ram=0)
    ref.start()
    conv = [{"role": "user", "content": text(1, 900)}]
    r1 = chat(ref, conv)
    conv_next = conv + [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]}]
    conv_next_user = conv_next + [{"role": "user", "content": text(13, 60)}]
    ref_text = chat(ref, conv_next_user)
    ref_img = chat(ref, image_conv())
    ref.stop()

    # first process: a text conversation, then another one, so the first folder is saved and stops
    a = persist_mmproj_server(tmp_path, disk_folder, **extra)
    a.start()
    r1 = chat(a, conv)
    conv_a = conv + [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]}]
    chat(a, [{"role": "user", "content": text(2, 900)}])
    a.stop()
    # the shutdown flush also saves the unrelated request's state (e2): the conversation's folder is e1
    assert os.path.exists(os.path.join(disk_folder, "e1", "meta.json")), os.listdir(disk_folder)

    # second process: a text turn that reuses the adopted folder, then an image turn
    s = persist_mmproj_server(tmp_path, disk_folder, **extra)
    s.start()
    text_body = chat(s, conv_a + [{"role": "user", "content": text(13, 60)}])
    n_prompt = text_body["usage"]["prompt_tokens"]
    img_body = chat(s, image_conv())
    log = read_log(s)
    s.stop()

    print("\n".join(l for l in log.splitlines() if "disk state" in l or "prompt disk_folder" in l))
    assert "GGML_ASSERT" not in log
    assert "prompt cache disk: adopted e1" in log
    assert "disk state load: e1 " in log
    assert text_body["timings"]["cache_n"] >= n_prompt - 120, (text_body["timings"], n_prompt)
    assert text_body["choices"][0]["message"]["content"] == ref_text["choices"][0]["message"]["content"]
    assert img_body["choices"][0]["message"]["content"] == ref_img["choices"][0]["message"]["content"]
    assert img_body["choices"][0]["message"]["content"] != ""


@pytest.mark.parametrize("change", ["no_mmproj", "other_mmproj"])
def test_restart_refuses_folder_with_other_mmproj(tmp_path, change):
    # the folder's media rows come from the projector it was saved with: a server with another projector (or none)
    # must not adopt it
    disk_folder = str(tmp_path / "disk_folder")
    a = persist_mmproj_server(tmp_path, disk_folder)
    a.start()
    r1 = chat(a, [{"role": "user", "content": text(1, 900)}])
    chat(a, [{"role": "user", "content": text(2, 900)}])
    a.stop()
    # the shutdown flush also saves the unrelated request's state (e2): the conversation's folder is e1
    assert os.path.exists(os.path.join(disk_folder, "e1", "meta.json")), os.listdir(disk_folder)
    mmproj = re.search(r"loaded multimodal model, '([^']+)'", read_log(a)).group(1)

    if change == "no_mmproj":
        extra = {"no_mmproj": True}
    else:
        # same size, other bytes (the last byte of the last tensor): the fingerprint hashes the whole file
        other = str(tmp_path / "other-mmproj.gguf")
        with open(mmproj, "rb") as f:
            data = bytearray(f.read())
        data[-1] ^= 0xFF
        with open(other, "wb") as f:
            f.write(data)
        extra = {"mmproj_file": other}

    conv = [{"role": "user", "content": text(1, 900)}]
    r1_text = r1["choices"][0]["message"]["content"]
    conv_next = conv + [{"role": "assistant", "content": r1_text}, {"role": "user", "content": text(13, 60)}]
    s = persist_mmproj_server(tmp_path, disk_folder, **extra)
    s.start()
    body = chat(s, conv_next)
    log = read_log(s)
    s.stop()

    assert "not adopted (settings differ: mmproj)" in log
    assert "disk state load" not in log
    assert body["timings"]["cache_n"] == 0
    assert not glob.glob(os.path.join(disk_folder, "e1")), "refused folder must be deleted"

    ref = make_server(tmp_path, cache_ram=0, **extra)
    ref.start()
    ref_body = chat(ref, conv_next)
    ref.stop()
    assert body["choices"][0]["message"]["content"] == ref_body["choices"][0]["message"]["content"]
