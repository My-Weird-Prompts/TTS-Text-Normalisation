# Pre-TTS text normalisation — evaluation (2026-10-15)

Code: `pipeline/audio/text_normalization.py`. Called from
`modal_app/stages/tts_parallel.py` (whole segments, before chunking) and
`modal_app/stages/generate_tts_parts.py`. Kill switch: `TTS_TN=0`.
Rerun the evaluation: `scripts/tn_eval.py` (header has the venv recipe).

## The problem

Chatterbox does no written-to-spoken normalisation. Confirmed from
`resemble-ai/chatterbox` master on 2026-10-15:

- `punc_norm()` (`src/chatterbox/tts.py`) only capitalises the first letter,
  collapses whitespace, maps `...`/`…`/`:`/`;`/` - ` to commas, `—`/`–` to `-`,
  straightens curly quotes and appends a full stop.
- The English tokenizer is BPE with 704 entries and only 265 merges, so
  effectively character-level. Digits and `$ % & ( )` are in vocab and pass
  through as single characters ("2026" → `2,0,2,6`). `€`, `™`, emoji and
  Hebrew become `[UNK]`, which `decode()` strips, so they are silently dropped.
- The README gives no normalisation guidance. Community issues (#284 numbers,
  #400 acronyms) recommend normalising before input.

The script prompts tell the writer to spell numbers out, but the instruction
does not hold. In the 60 latest published scripts (pulled with
`scripts/pull_transcripts.py -n 60`), 57 contained digit-bearing tokens, about
1,000 in total. The most common were `v2`, `F1`, `2025`, `26.04`, `H100`,
`DDR5-6000`, `$1,000` and `84.7%`.

## What was evaluated

| Candidate | Result |
|---|---|
| `nemo_text_processing==1.2.0` alone (WFST, `input_case="cased"`) | Good on years, money, percentages, counts, units and `C++`. Wrong on tech tokens: `26.04.1` → "april first twenty six"; `6.12.5` → "six. twelve point five" (the stray full stop causes a pause); `9950X` → "nine thousand nine hundred fifty X"; `80/20` → "eighty twentieths"; `78 hp` → "seventy eight GP"; `1.2L` → "one dot two L"; identifiers → "dash … dash". It lowercases month names. |
| qwen2.5:1.5b-instruct (ollama, CPU, greedy decoding, strict "change only unreadable tokens" prompt) | On 80 hard sentences: digits left in 55/80, words dropped in 17/80, paraphrased ("packet.ai puts…" → "Packet AI achieves…"). Rejected. |
| qwen2.5:0.5b-instruct | Digits left in 72/80, words dropped in 29/80, hallucinated ("A10G is a dollar" → "A ten thousand dollars is A one hundred dollars"). Rejected. |
| Hugging Face search for small English TN models | None at a usable size. Searching "text normalization" returns models for other languages or for ASR ITN. `TontaubeAI/TontaubeV1-Verbalizer` (Qwen3-1.7B, Aug 2026) is unevaluated, and its own card warns it may change wording. |
| `wetext` | Its own PyPI example reads "$12.50" as "twelve point five dollars". Not tested further. |

Qwen3 could not be tested: the local ollama 0.6.5 is too old to pull it.

## What shipped

A regex pre-pass for the tokens NeMo gets wrong, then NeMo, then month
capitalisation restored, then a residual check that logs leftover tokens
without fixing them. Only sentences containing a digit, a symbol or a domain
are touched; every other sentence passes through byte-identical.

Results on the 60 scripts (9,897 turns): 625 turns changed, 0 residual
unspeakable tokens, 20 s on a laptop CPU for the whole corpus (about 0.3 s per
episode). With the grammars precompiled into the image (`/opt/nemo-tn-cache`,
built in `modal_app/app_config.py`), NeMo loads in about 1 s. Compiling the
grammars from scratch takes minutes, which is why they are built into the image.

Examples:

| In | Out |
|---|---|
| `Ubuntu 26.04.1 ships kernel 6.12.5` | Ubuntu twenty-six oh four point one ships kernel six point twelve point five |
| `RTX 4090 and a Ryzen 9 9950X` | RTX forty ninety and a Ryzen nine ninety-nine fifty X |
| `Peugeot 208`, `BMW 320i`, `Fiat 500` | Peugeot two oh eight, BMW three twenty i, Fiat five hundred |
| `78 hp and a 1.2L three-cylinder` | seventy eight horsepower and a one point two litre three-cylinder |
| `rated it 2.1/5`, `1.5M units` | two point one out of five, one point five million units |
| `parakeet-tdt-0.6b-v2`, `GPT-4o`, `x86-64` | parakeet tdt zero point six B v two, GPT four-oh, x eighty-six sixty-four |

## Known limits

- Code read aloud is verbalised literally (`-O2` → "dash O two", `sched_ext` →
  "sched underscore ext"). That is acceptable for dialogue.
- The rule "capitalised name + 3–4 digit number = model number" relies on the
  stoplist `_NOT_A_NAME` to skip quantity words such as "About 250" or
  "Over 300". A new false positive is fixed by adding the word to that list.
- Em dashes are left for Chatterbox's `punc_norm` to handle (`—` → `-`).

Not verified yet: an audio A/B listen on a real episode. The first episode
rendered with this pass is the check.
