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

Strata's measurements (RTX PRO 5000, tok/s, default list then the chosen one): Russian 180.0 → 227.6 (`cyrillic`),
French 221.9 → 249.1, German 211.7 → 233.6, Spanish 220.1 → 244.5, Polish 188.4 → 203.2 (`latin`), English 265.2 →
266.0 (`latin`); Chinese 238.4 → 199.2 and Japanese 222.2 → 194.4 with `latin`. The installer's launchers follow its
choice by the computer's languages (`auto`): any Chinese, Japanese or Korean locale keeps `cjk`, else a Cyrillic,
Arabic or Latin-script non-English one picks that list, else `cjk`.
