#!/usr/bin/env python3
# One benchmark request: 256 greedy tokens after a prompt of benches/qwen4-curves/prompts, no prompt reuse.
#   request.py completion PORT prompts/codegen-16384.prompt   llama.cpp-style /completion (the .prompt file carries the
#                                                             Qwen4 chat template, thinking off)
#   request.py chat PORT prompts/codegen-16384.txt            OpenAI-style /v1/chat/completions (the .txt file is the
#                                                             user message; thinking off through the request)
# Prints the engine's own prompt and generation rates (its "timings" block).
import json
import sys
import urllib.request

mode, port, path = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path, encoding='utf-8').read()
if mode == 'completion':
    url, req = '/completion', {"prompt": text, "n_predict": 256, "temperature": 0, "cache_prompt": False, "ignore_eos": True}
else:
    url, req = '/v1/chat/completions', {"messages": [{"role": "user", "content": text}], "max_tokens": 256, "temperature": 0,
                                        "top_k": 1, "top_p": 1, "seed": 1234, "stream": False, "cache_prompt": False,
                                        "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False},
                                        "reasoning_effort": "none"}
r = urllib.request.Request(f'http://127.0.0.1:{port}{url}', json.dumps(req).encode(), {'Content-Type': 'application/json'})
j = json.load(urllib.request.urlopen(r, timeout=1800))
t = j.get('timings', {})
msg = (f"{path}: prompt {t.get('prompt_n')} tokens, {t.get('prompt_per_second', 0):.1f} t/s | generated {t.get('predicted_n')} "
       f"tokens, {t.get('predicted_per_second', 0):.2f} t/s | drafts accepted {t.get('draft_n_accepted', '-')}")
print(msg)  # noqa: NP100
