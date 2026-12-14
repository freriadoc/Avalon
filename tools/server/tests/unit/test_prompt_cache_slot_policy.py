# Tests for which prompt the server keeps, and which one it reuses:
#   --cache-min-tokens, and the cache winning a slot against a longer match
#
# Needs a model: LLAMA_TEST_MODEL=<gguf>. Prompts are token id lists, so random-weight models without a real tokenizer
# work (e.g. from `test-llama-archs -a qwen3next -o DIR`; raise their context_length metadata to >= 8192).
# Run CPU-only with HIP_VISIBLE_DEVICES= / CUDA_VISIBLE_DEVICES=.
import os
import random
import socket
import tempfile

import pytest
from utils import *

pytestmark = pytest.mark.skipif(not os.environ.get("LLAMA_TEST_MODEL"),
                                reason="set LLAMA_TEST_MODEL to a local GGUF to run the prompt cache slot tests")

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
    s.cache_ram = 64
    fd, s.log_path = tempfile.mkstemp(suffix=".log", dir=tmp_path)
    os.close(fd)
    for k, v in kwargs.items():
        setattr(s, k, v)
    return s


def toks(seed, n):
    rng = random.Random(seed)
    # avoid the lowest ids (special tokens of the test vocab)
    return [rng.randrange(4, N_VOCAB) for _ in range(n)]


def complete(s, prompt_tokens, **extra):
    res = s.make_request("POST", "/completion", data={
        "prompt": prompt_tokens, "cache_prompt": True, "id_slot": 0,
        "return_tokens": True, "temperature": 0.0, "top_k": 1, "n_predict": 16, "ignore_eos": True, **extra,
    })
    assert res.status_code == 200, res.body
    return res.body


def read_log(s):
    with open(s.log_path) as f:
        return f.read()


def run_ab(s, n_turns=2):
    """two conversations alternating on one slot; from the second turn on, a turn can only be reused from the cache"""
    convs = {"A": toks(1, 1200), "B": toks(2, 1200)}
    out = []
    for turn in range(n_turns):
        for name in ("A", "B"):
            body = complete(s, convs[name])
            out.append((name, turn, len(convs[name]), body["timings"]["cache_n"]))
            convs[name] = convs[name] + body["tokens"] + toks(100 + turn * 2 + (name == "B"), 200)
    return out


def test_min_tokens_keeps_prompts_out_of_cache(tmp_path):
    # a slot switching between two conversations keeps only the last one, so the next turn of the other comes from the
    # prompt cache. With --cache-min-tokens above every prompt length nothing is kept, and those turns must fall back
    # to re-processing
    (tmp_path / "base").mkdir()
    base = make_server(tmp_path / "base", cache_ram=64)
    base.start()
    base_hits = run_ab(base)
    base.stop()

    (tmp_path / "flag").mkdir()
    s = make_server(tmp_path / "flag", cache_ram=64, cache_min_tokens=100000)  # nothing is long enough to be kept
    s.start()
    flag_hits = run_ab(s)
    log = read_log(s)
    s.stop()

    # turns after the first: the slot holds the other conversation, so only the cache can serve them
    kept_base = [c for _, turn, _, c in base_hits if turn > 0]
    kept_flag = [c for _, turn, _, c in flag_hits if turn > 0]
    print(base_hits, flag_hits)
    assert "below --cache-min-tokens" in log
    assert max(kept_base) >= 1000, kept_base
    assert all(c < 100 for c in kept_flag), kept_flag


def test_longer_match_in_an_entry_load_would_refuse_does_not_swap(tmp_path):
    # the swap must only ask for entries load() would actually accept. the slot here is nearly reused
    # (f_keep 0.94 >= 0.5, so load() is skipped and the margin decides alone), and the cache entry does
    # reach 1024 tokens beyond the slot's match - but load() would refuse it: it reuses a smaller share
    # of itself than the slot already does. swapping would copy the slot's whole state, reload nothing,
    # and repeat every turn. before load()'s rules were mirrored into best_lcp, this logged
    # "longer match ... swapping" and paid the copy
    shared = toks(7, 2000)
    etok   = toks(9, 4000)
    keep   = shared + toks(8, 100)     # the slot's conversation: 2000 of its ~2130 tokens match the next request
    entry  = shared + etok             # cached entry: matches 3500 of the request but covers only 57% of itself
    req    = shared + etok[:1500]      # a strict prefix of the entry: 3500 cache match, 1500 beyond the slot's 2000
    s = make_server(tmp_path)
    s.start()
    complete(s, entry)                          # the cache holds the entry
    complete(s, keep)                           # the slot now holds the nearly-reusable conversation
    body = complete(s, req)
    log = read_log(s)
    s.stop()
    assert "longer match" not in log
    # the request falls back to the slot's own shared prefix (checkpoint-granular, ~1700 of the 2000 it
    # shares); with the swap firing it would instead come from the entry at ~3500
    assert 1000 < body["timings"]["cache_n"] < 2500, body["timings"]


def test_cache_longer_match_used_over_the_slot(tmp_path):
    # production pattern: a big and a small conversation share a long system prompt and alternate on one slot.
    # Switching from the small one back to the big one keeps most of the slot (f_keep >= 0.5), but the cache holds a
    # much longer match: it must be used instead of re-processing the big conversation
    shared = toks(7, 1500)
    convs = {"big": shared + toks(8, 3000), "small": shared + toks(9, 200)}
    s = make_server(tmp_path)
    s.start()
    res = []
    for turn in range(3):
        for name in ("big", "small"):
            body = complete(s, convs[name])
            res.append((name, turn, len(convs[name]), body["timings"]["cache_n"]))
            convs[name] = convs[name] + body["tokens"] + toks(200 + turn * 2 + (name == "small"), 100)
    log = read_log(s)
    s.stop()

    print(res)
    assert "longer match" in log
    for name, turn, n_prompt, cache_n in res:
        if turn > 0:
            assert cache_n >= n_prompt - 100 - 16 - 1, (name, turn, n_prompt, cache_n)
