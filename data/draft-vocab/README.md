# MTP draft vocabularies

The token lists an MTP draft may propose: `llama-server --spec-draft-vocab <file>` cuts the draft's LM head to them at
load (FR-Spec). A smaller head makes each draft step faster; a token outside the list is never drafted, so the list
should hold the language of the answers. The files are little-endian int32 token ids, for the tokenizer of Qwen3.8 and
Qwen4 (248,320 tokens).

They are **Strata's** (https://github.com/Niko1221/Strata, MIT, `terminal/data/draft_vocab*.bin` at commit
`3f72fa282`, license in `licenses/LICENSE-strata`), copied as they are under the name of their choice there:

| File | Tokens | Holds |
|---|---|---|
| `cjk.bin` | 106,299 | English and code, and every Chinese, Japanese and Korean token (Strata's default, `draft_vocab.bin`) |
| `en.bin` | 40,525 | English and code |
| `fr.bin` | 46,211 | `en` and the tokens of 99 % of a French Wikipedia corpus |
| `latin.bin` | 62,102 | `en` and the tokens of German, Spanish, French and Polish text |
| `cyrillic.bin` | 58,963 | `en` and every Cyrillic token |
| `arabic.bin` | 49,318 | `en` and every Arabic token |
| `en-fr.bin` | 69,948 | drluoto's 65,536-token FR-Spec list (below) and the French tokens of Strata's `fr` |

Strata's measurements (RTX PRO 5000, tok/s, default list then the chosen one): Russian 180.0 → 227.6 (`cyrillic`),
French 221.9 → 249.1, German 211.7 → 233.6, Spanish 220.1 → 244.5, Polish 188.4 → 203.2 (`latin`), English 265.2 →
266.0 (`latin`); Chinese 238.4 → 199.2 and Japanese 222.2 → 194.4 with `latin`. The installer's launchers follow its
choice by the computer's languages (`auto`): any Chinese, Japanese or Korean locale keeps `cjk`, else a Cyrillic,
Arabic or Latin-script one other than English and French picks that list, else (English, French, no locale) `en-fr`.

`en-fr.bin` is ours: the 65,536 tokens of drluoto's FR-Spec list (https://github.com/drluoto/llama.cpp, branch
`frspec-qwen4exp-strix`, `scripts/frspec`, MIT: the 33,762 tokens of the frequency map `tokenfrekvens2.json`, from code,
English documentation and agent traces, then the lowest unseen token ids, the BPE merge order) and the 5,686 tokens of
Strata's `fr` that are not in its `en` (French Wikipedia), 1,274 of them already in drluoto's list. Tokens outside the
list (lower is better): English prose 2.45 % (`latin` 4.99 %, `cjk` 6.14 %), English technical text 0.76 % (2.74 %,
3.02 %), code 0.06 %, a French novel 3.00 % (`latin` 3.02 %, drluoto's list alone 14.27 %). Qwen3.8-Flash-Next, its MTP
head with drluoto's list (FR-Spec file) against this one: English essay 108.7 / 109.9 against 108.8 / 109.2 t/s, French
essay 98.2 / 99.6 against 110.6 / 109.0.
