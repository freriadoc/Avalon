#!/usr/bin/env python3
"""WS-0.3 engine facts: Avalon slot save/restore + KV bytes-per-token probe.

Measures, against a RUNNING llama-server (Avalon) with --slot-save-path set:
  - slot save time / restore time / file size at fixed context checkpoints
  - KV + recurrent-state bytes per token (slope of file size vs tokens)
  - greedy-output equivalence across a save/erase/restore round-trip
    (continue generation from restored state vs fresh re-prefill reference)

Protocol per checkpoint N:
  1. erase slot, fill with prompt P (~N tokens, cache_prompt), generate A (64 tok, greedy)
  2. save slot -> n_saved, n_written bytes, wall time
  3. erase slot (clobber), restore -> n_restored, n_read, wall time
  4. continue: prompt P+A, n_predict 32, greedy  -> output B (uses restored state;
     prompt_n ~0-2 proves the restored state was actually reused)
  5. erase, same continue request -> output R (fresh-prefill ground truth)
  6. B == R  => equivalence PASS

Run on the drone. Requires: server up with --slot-save-path and a single slot.
Example:
  python3 engine_facts.py --base-url http://127.0.0.1:8081 --label q8k_q4v \
      --out /home/otavio/bench/ws03/results_q8k_q4v.json
"""
import argparse
import json
import random
import time
import urllib.request
import urllib.error

CHECKPOINTS = [10_000, 40_000, 74_000]
N_GEN_PREFILL = 64   # tokens generated during the fill step (state = P + 64)
N_GEN_CONT = 32      # tokens compared between restored-state and fresh-prefill runs
FILL_TIMEOUT = 900   # 74k prefill at ~1k t/s is ~70s; be generous
REST_TIMEOUT = 300

WORDS = ("moon river stone cloud harvest ember lantern meadow signal harbor copper "
         "winter mosaic thicket beacon drizzle cobalt thistle anchor orchard prism "
         "granite ferris saffron willow cobble marigold basin quartz nectar tundra "
         "clover summit ripple barnacle juniper cascade ledge fathom alcove trellis "
         "ember glade kestrel marl opal plank reef shale thorn urn veldt wick yarrow "
         "zephyr amber brine cairn dell elm fen gully heath inlet").split()


def req(base_url, path, payload=None, timeout=60, method=None):
    url = base_url + path
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(url, data=data, method=method or ("POST" if data else "GET"))
    r.add_header("Content-Type", "application/json")
    t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        body = json.loads(resp.read())
        return body, time.perf_counter() - t0


def token_count(base_url, text):
    body, _ = req(base_url, "/tokenize", {"content": text})
    return len(body["tokens"])


def make_filler(seed, target_tokens, base_url):
    """Deterministic filler text sized to ~target_tokens (exact count returned)."""
    rng = random.Random(seed)
    para = " ".join(rng.choice(WORDS) for _ in range(9))
    k = max(1, target_tokens // 13)  # ~13 tokens per paragraph line empirically
    text = ("Draft memorandum. " + (para + " ") * k).strip()
    n = token_count(base_url, text)
    return text, n


def completion(base_url, prompt, n_predict, seed, timeout):
    payload = {
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
        "seed": seed, "cache_prompt": True, "id_slot": 0,
        "min_tokens": n_predict,  # never stop early; comparable lengths
    }
    return req(base_url, "/completion", payload, timeout=timeout)


def checkpoint(base_url, n_target, seed, slot_dir, label):
    out = {"target_tokens": n_target}
    filler, n_fill = make_filler(42 + n_target // 1000, n_target, base_url)

    # 1. erase + fill + generate A
    req(base_url, "/slots/0?action=erase", method="POST", timeout=30)
    body, t = completion(base_url, filler, N_GEN_PREFILL, seed, FILL_TIMEOUT)
    out["fill"] = {"wall_s": round(t, 3), "prompt_n": body["timings"]["prompt_n"],
                   "prompt_tps": round(body["timings"]["prompt_per_second"], 1),
                   "gen_tps": round(body["timings"]["predicted_per_second"], 1)}
    cont_prompt = filler + body["content"]  # P + A as one string

    # 2. save
    fname = f"{label}_{n_target}.bin"
    body, t = req(base_url, "/slots/0?action=save", {"filename": fname}, REST_TIMEOUT)
    out["save"] = {"wall_s": round(t, 3), "n_saved": body.get("n_saved"),
                   "bytes": body.get("n_written"), "file": fname}

    # 3. clobber + restore
    req(base_url, "/slots/0?action=erase", method="POST", timeout=30)
    body, t = req(base_url, "/slots/0?action=restore", {"filename": fname}, REST_TIMEOUT)
    out["restore"] = {"wall_s": round(t, 3), "n_restored": body.get("n_restored"),
                      "n_read": body.get("n_read")}

    # 4. continue from restored state -> B
    body, t = completion(base_url, cont_prompt, N_GEN_CONT, seed, FILL_TIMEOUT)
    out["cont_restored"] = {"wall_s": round(t, 3),
                            "prompt_n": body["timings"]["prompt_n"],
                            "ttft_s": round(body["timings"].get("prompt_ms", 0) / 1000, 3)}
    b_text = body["content"]

    # 5. fresh-prefill reference -> R
    req(base_url, "/slots/0?action=erase", method="POST", timeout=30)
    body, t = completion(base_url, cont_prompt, N_GEN_CONT, seed, FILL_TIMEOUT)
    out["cont_fresh"] = {"wall_s": round(t, 3), "prompt_n": body["timings"]["prompt_n"]}
    r_text = body["content"]

    # 6. equivalence
    out["equiv_pass"] = b_text == r_text
    out["match_len"] = len(b_text)
    if not out["equiv_pass"]:
        # rerun B once to rule out sampling nondeterminism before declaring a gap
        req(base_url, "/slots/0?action=restore", {"filename": fname}, REST_TIMEOUT)
        body2, _ = completion(base_url, cont_prompt, N_GEN_CONT, seed, FILL_TIMEOUT)
        out["equiv_retry_pass"] = body2["content"] == r_text
        i = next((k for k, (x, y) in enumerate(zip(b_text, r_text)) if x != y),
                 min(len(b_text), len(r_text)))
        out["first_divergence_pos"] = i
        out["restored_tail"] = b_text[max(0, i - 40):i + 60]
        out["fresh_tail"] = r_text[max(0, i - 40):i + 60]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8081")
    ap.add_argument("--label", required=True, help="KV config label, used in filenames")
    ap.add_argument("--checkpoints", default=",".join(str(c) for c in CHECKPOINTS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    results = {"label": args.label, "engine_base_url": args.base_url,
               "checkpoints": []}
    for n in (int(x) for x in args.checkpoints.split(",")):
        print(f"== checkpoint {n} ==", flush=True)
        r = checkpoint(args.base_url, n, args.seed, None, args.label)
        results["checkpoints"].append(r)
        print(json.dumps(r, indent=1), flush=True)

    # bytes/token: linear fit over (n_saved, bytes) points
    pts = [(c["save"]["n_saved"], c["save"]["bytes"]) for c in results["checkpoints"]]
    if len(pts) >= 2:
        (x1, y1), (x2, y2) = pts[0], pts[-1]
        results["bytes_per_token"] = round((y2 - y1) / (x2 - x1), 2)
        results["state_overhead_bytes"] = round(y1 - x1 * results["bytes_per_token"])
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(json.dumps({"bytes_per_token": results.get("bytes_per_token"),
                      "state_overhead_bytes": results.get("state_overhead_bytes")}), flush=True)


if __name__ == "__main__":
    main()
