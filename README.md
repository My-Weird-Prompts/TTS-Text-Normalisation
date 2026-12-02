# TTS Text Normalisation

Written-to-spoken text normalisation for text-to-speech: it turns `2026`, `$1,000`, `84.7%`, `26.04.1` or `RTX 4090`
into words a TTS model reads correctly. It is deterministic, has no model weights, and leaves ordinary sentences alone.

It is the pass that [My Weird Prompts](https://myweirdprompts.com) runs on every script before synthesis (Chatterbox
and OmniVoice voices), extracted here as a standalone package. Source of truth for the pipeline copy:
`My-Weird-Prompts/pipeline/audio/text_normalization.py` and `tts_pronunciation.py` (copied 2026-12-02).

## Why rules and not a model

Many TTS models, Chatterbox among them, do no normalisation of their own: digits and symbols reach the model as raw
characters and are read however it guesses. Telling a script-writing LLM to "spell out numbers" doesn't hold: a scan of
60 published scripts found about 1,000 digit-bearing tokens in 57 of them.

We evaluated the options on 2026-10-15 (full write-up in [`docs/2026-10-15-tts-text-normalisation.md`](docs/2026-10-15-tts-text-normalisation.md)):

| Candidate | Result on 80 hard sentences |
|---|---|
| NeMo `nemo_text_processing` (WFST) alone | Good on years, money, percent, units; wrong on tech tokens (`26.04.1` → "april first twenty six") |
| qwen2.5 1.5B instruct as normaliser | Digits left in 55/80, words dropped in 17/80 |
| qwen2.5 0.5B instruct | Digits left in 72/80, words dropped in 29/80, hallucinated |
| Small English TN models on Hugging Face | None at a usable size (2026-10) |
| **Rules + NeMo (this package)** | **0 residual tokens**, 1 word-level change; 60 scripts in 20 s on a laptop CPU |

## What it does

For each sentence that contains a digit, symbol or domain (everything else passes through byte-identical):

1. **Tech rules** (regex pre-pass) for tokens NeMo reads wrongly: versions (`6.12.5`), model numbers (`9950X`,
   `RTX 4090`, `BMW 320i`), ratios (`80/20`), identifiers (`parakeet-tdt-0.6b-v2`).
2. **NeMo English WFST normaliser** for years, money, percent, decimals, counts, units, domains, `C++`.
3. Month names re-capitalised (NeMo lowercases them).
4. **Residual check**: anything still unspeakable is reported, not guessed.

Then a **pronunciation pass** (`pronunciation.py`): small whole-token overrides for confirmed mispronunciations, Hebrew
term respellings (`hebrew_respellings.json`, each one checked by ASR on rendered audio), and a conservative contraction
pass ("it is remarkable" → "it's remarkable") that keeps ALLCAPS emphasis and clause-final verbs.

| In | Out |
|---|---|
| `Ubuntu 26.04.1 ships kernel 6.12.5` | Ubuntu twenty-six oh four point one ships kernel six point twelve point five |
| `RTX 4090 and a Ryzen 9 9950X` | RTX forty ninety and a Ryzen nine ninety-nine fifty X |
| `78 hp and a 1.2L three-cylinder` | seventy eight horsepower and a one point two litre three-cylinder |
| `rated it 2.1/5`, `1.5M units` | two point one out of five, one point five million units |

## Use

```bash
uv add "tts-text-normalisation[nemo] @ git+https://github.com/My-Weird-Prompts/TTS-Text-Normalisation"
```

```python
from tts_text_normalisation import normalise, normalize_script_segments
normalise("In 2026 it rose 84.7% to $1,000.")
# dialogue scripts: [{"speaker": "Herman", "text": "..."}] -> (segments, stats)
segments, stats = normalize_script_segments(segments)
```

CLI: `tts-normalise FILE` (or stdin) writes normalised text to stdout and reports residual tokens on stderr.

Without the `nemo` extra, only the rule and pronunciation passes run (it degrades safely). NeMo compiles its grammars
on first use, which takes minutes; set `NEMO_TN_CACHE_DIR` to a persistent directory (we bake it into the container
image) and later loads take about a second.

Switches (environment): `TTS_TN=0` disables the number/symbol pass, `TTS_CONTRACTIONS=0` the contraction pass,
`TTS_HEBREW_RESPELL=0` the Hebrew respellings.

## Limits

- Code read aloud is verbalised literally (`-O2` → "dash O two").
- "Capitalised name + 3–4 digit number = model number" relies on the `_NOT_A_NAME` stoplist; a new false positive is
  fixed by adding the word there.
- English only.

## Licence

MIT.
