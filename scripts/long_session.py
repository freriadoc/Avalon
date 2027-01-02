#!/usr/bin/env python3
# One long conversation against an OpenAI-compatible server: each turn hands over about 3K tokens of real source code and asks
# for a one-line summary; every 6th turn also plants a fact. The conversation grows to about 115K tokens, then every fact is
# asked for. Per turn: the tokens the server had to read (small when the earlier turns come from its cache) and the speeds.
#   long_session.py --base http://127.0.0.1:8097 --out long.json
import argparse
import glob
import json
import sysconfig
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=115000)
ap.add_argument("--timeout", type=float, default=300)
a = ap.parse_args()

src = "".join(open(f, encoding="utf-8", errors="ignore").read() for f in sorted(glob.glob(sysconfig.get_paths()["stdlib"] + "/[a-o]*.py")))
FACTS = [("the staging database port", "54017"), ("the release codename", "BRASS HERON"), ("the on-call rotation lead", "Ilse Varga"),
         ("the cache bucket name", "tessera-cold-9"), ("the build freeze date", "March 14"), ("the canary region", "eu-north-3"),
         ("the retry budget per request", "7"), ("the archive passphrase hint", "violet anchor")]


def chat(msgs, n):
    body = {"messages": msgs, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=a.timeout))
    return time.time() - t, r


msgs, rows, planted, pos, turn = [], [], [], 0, 0
while True:
    turn += 1
    chunk = src[pos:pos + 9000]
    pos += 9000
    text = f"File part {turn}:\n```python\n{chunk}\n```\nIn one sentence, what is this part mostly about?"
    if turn % 6 == 1 and len(planted) < len(FACTS):
        k, v = FACTS[len(planted)]
        planted.append((k, v, turn))
        text += f"\nAlso note for later: {k} is {v}."
    msgs.append({"role": "user", "content": text})
    try: dt, r = chat(msgs, 100)
    except Exception as e:   # a server that stops answering: keep what there is
        print(f"turn {turn}: NO ANSWER within {a.timeout:.0f} s ({type(e).__name__}); stopped", flush=True)  # noqa: NP100
        json.dump({"turns": rows, "hung_at_turn": turn}, open(a.out, "w"), indent=1)
        raise SystemExit(2)
    m = r["choices"][0]["message"]
    tm = r.get("timings", {})
    u = r.get("usage", {})
    msgs.append({"role": "assistant", "content": m.get("content") or ""})
    rows.append({"turn": turn, "total": u.get("total_tokens"), "read": tm.get("prompt_n"), "cached": tm.get("cache_n"), "prompt_tps": tm.get("prompt_per_second"),
                 "decode_tps": tm.get("predicted_per_second"), "wall": round(dt, 2), "answer": (m.get("content") or "")[:120]})
    print(f"turn {turn:2d}  total {u.get('total_tokens'):6d}  read {tm.get('prompt_n')}  prompt {tm.get('prompt_per_second', 0):7.0f} t/s  decode {tm.get('predicted_per_second', 0):6.1f} t/s  wall {dt:5.1f}s", flush=True)  # noqa: NP100
    json.dump({"turns": rows, "partial": True}, open(a.out, "w"), indent=1)
    if (u.get("total_tokens") or 0) > a.limit or pos >= len(src): break
q = "Now list, one per line as `name: value`, every item I asked you to note for later: " + "; ".join(k for k, _, _ in planted) + "."
msgs.append({"role": "user", "content": q})
dt, r = chat(msgs, 300)
ans = r["choices"][0]["message"].get("content") or ""
tm = r.get("timings", {})
found = [(k, v, t, v.lower() in ans.lower()) for k, v, t in planted]
json.dump({"turns": rows, "facts": found, "final_answer": ans, "final_timings": tm}, open(a.out, "w"), indent=1)
import statistics as st  # noqa: E402
print("turns", len(rows), "final total", rows[-1]["total"], "tokens")  # noqa: NP100
print("tokens read per turn after the first: median", st.median(x["read"] for x in rows[1:]), "max", max(x["read"] for x in rows[1:]))  # noqa: NP100
print("decode t/s: first 5 turns", round(st.median(x["decode_tps"] for x in rows[:5]), 1), " last 5 turns", round(st.median(x["decode_tps"] for x in rows[-5:]), 1))  # noqa: NP100
for k, v, t, ok in found: print(("FOUND " if ok else "MISSED"), f"turn {t:2d}", k)  # noqa: NP100
print(f"facts recalled: {sum(f[3] for f in found)} of {len(found)}")  # noqa: NP100
