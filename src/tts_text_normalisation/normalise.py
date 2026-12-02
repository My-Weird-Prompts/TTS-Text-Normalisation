"""
Written-to-spoken text normalisation (TN) before Chatterbox TTS.

Why this exists (2026-10-15): Chatterbox does no normalisation of its own.
`punc_norm()` in chatterbox/tts.py only tidies punctuation; its English
tokenizer is near character-level, so "2026", "$1,000", "84.7%" and "H100"
reach the model as raw characters and are read however T3 guesses. The
script prompts say "spell out numbers", but a scan of the 60 latest published
scripts found ~1,000 digit-bearing tokens in 57 of them — the instruction
does not hold. This pass makes it hold deterministically.

Pipeline, per sentence that contains a digit or symbol (others pass through
untouched, so ordinary dialogue is never altered):

  1. _TECH_RULES — regex pre-pass for tokens NeMo reads wrongly. Measured on
     the 60-script corpus, NeMo alone turns "26.04.1" into "april first twenty
     six", "6.12.5" into "six. twelve point five" (stray full stop = pause),
     "9950X" into "nine thousand nine hundred fifty X", "80/20" into "eighty
     twentieths", and file-name identifiers into "dash ... dash ...".
  2. NeMo `nemo_text_processing` English WFST normaliser (deterministic; no
     model weights). Handles years, money, percent, decimals, counts, units,
     domains ("packet.ai" -> "packet dot ai"), "C++", "vs".
  3. Month-name capitalisation restored (NeMo lowercases "March" -> "march").
  4. Residual check: any digit / symbol still present is logged, not fixed.

Small LLMs were evaluated as the normaliser and rejected (2026-10-15, 80 hard
sentences, CPU via ollama): qwen2.5 1.5B-instruct left digits in 55/80 and
dropped words in 17/80; 0.5B left 72/80 and hallucinated ("A10G is a dollar"
-> "A ten thousand dollars is A one hundred dollars"). NeMo: 0 residual, 1
word-level change. No English TTS-normalisation model exists on Hugging Face
at a usable size; see docs/2026-10-15-tts-text-normalisation.md.

Degrades safely: if nemo_text_processing cannot be imported, step 2 is skipped
and the rules still run. Kill switch: TTS_TN=0.
"""

from __future__ import annotations

import logging
import os
import re
import threading

log = logging.getLogger(__name__)

# Sentences without any of these are returned untouched.
_NEEDS_TN = re.compile(r"[0-9$%&@#+/=~^*<>£€]|\w\.(?:com|ai|io|org|net|dev|co|app)\b")

_MAGNITUDE = {"M": "million", "B": "billion", "K": "thousand", "L": "litre"}

# Anything still unspeakable after normalisation.
_RESIDUAL = re.compile(r"\S*[0-9$%&@#=~^*<>£€]\S*")

_ONES = "zero one two three four five six seven eight nine".split()
_TEENS = ("ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
          "eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _two(n: int) -> str:
    """0-99 as words; "twenty-six" style."""
    if n < 10:
        return _ONES[n]
    if n < 20:
        return _TEENS[n - 10]
    t, o = divmod(n, 10)
    return _TENS[t] + ("" if o == 0 else "-" + _ONES[o])


def _pair(s: str) -> str:
    """A two-digit group as spoken inside a model/version number: "04" -> "oh four"."""
    if len(s) == 2 and s[0] == "0":
        return "oh " + _ONES[int(s[1])]
    return _two(int(s))


def _model_number(digits: str) -> str:
    """Digits inside a product name, read the way people say them.

    "100" -> "one hundred", "620" -> "six twenty", "9950" -> "ninety-nine fifty",
    "4090" -> "forty ninety", "2000" -> "two thousand", "7" -> "seven".
    """
    n = len(digits)
    if n <= 2:
        return _two(int(digits))
    if n == 3:
        if digits[1:] == "00":
            return _ONES[int(digits[0])] + " hundred"
        return _ONES[int(digits[0])] + " " + _pair(digits[1:])
    if n == 4:
        if digits[1:] == "000":
            return _ONES[int(digits[0])] + " thousand"
        if digits[2:] == "00":
            return _two(int(digits[:2])) + " hundred"
        return _two(int(digits[:2])) + " " + _pair(digits[2:])
    return " ".join(_ONES[int(c)] for c in digits)


def _letters(s: str) -> str:
    # Keep letter runs as-is (Chatterbox handles "H", "DDR", "MI" acceptably;
    # see tts_pronunciation.py on why letter spell-out was removed).
    return s


def _alnum_token(m: re.Match) -> str:
    """Letters+digits product token: H100, R620, DDR5, A10G, MI300X, 9950X, F1, IP67."""
    tok = m.group(0)
    parts = re.findall(r"[A-Za-z]+|\d+", tok)
    out = []
    for p in parts:
        out.append(_model_number(p) if p.isdigit() else _letters(p))
    return " ".join(out)


def _dotted_version(m: re.Match) -> str:
    """6.12.5 -> six point twelve point five; 26.04.1 -> twenty-six oh four point one."""
    parts = m.group(0).split(".")
    if len(parts[0]) == 2 and len(parts[1]) == 2 and parts[1].startswith("0"):
        # Ubuntu-style YY.MM(.P)
        head = f"{_two(int(parts[0]))} {_pair(parts[1])}"
        rest = parts[2:]
    else:
        head = _two(int(parts[0])) if len(parts[0]) <= 2 else _model_number(parts[0])
        rest = parts[1:]
    for p in rest:
        head += " point " + (_two(int(p)) if len(p) <= 2 and not p.startswith("0") or p == "0"
                             else " ".join(_ONES[int(c)] for c in p))
    return head


def _ubuntu_release(m: re.Match) -> str:
    return f"{_two(int(m.group(1)))} {_pair(m.group(2))}"


def _identifier(m: re.Match) -> str:
    """parakeet-tdt-0.6b-v2 -> parakeet tdt zero point six B v two.

    Hyphen/underscore-joined lowercase identifiers with a digit (model and file
    names). NeMo reads every '-' as "dash"; splitting to words reads naturally.
    """
    pieces = re.split(r"[-_]", m.group(0))
    out = []
    for p in pieces:
        mm = re.fullmatch(r"(\d+)\.(\d+)([a-zA-Z]?)", p)
        if mm:  # 0.6b
            s = f"{_two(int(mm.group(1)))} point {' '.join(_ONES[int(c)] for c in mm.group(2))}"
            out.append(s + (" " + mm.group(3).upper() if mm.group(3) else ""))
            continue
        mm = re.fullmatch(r"(\d+)([a-zA-Z])", p)
        if mm and mm.group(2).lower() in "bmk":  # 110m, 70b
            out.append(f"{_model_number(mm.group(1))} {mm.group(2).upper()}")
            continue
        mm = re.fullmatch(r"([a-zA-Z]+)(\d+)", p)
        if mm:  # v2, ctc3
            out.append(f"{mm.group(1)} {_model_number(mm.group(2))}")
            continue
        out.append(_model_number(p) if p.isdigit() else p)
    return " ".join(out)


# Capitalised words that precede a quantity, not a model name.
_NOT_A_NAME = frozenset("""
About Above Across After Almost Among Another Around At Before Below Between By
Exactly First For From Just Last Like Maybe More Nearly Next Of Off On Only Over
Past Per Roughly Since Some Than That The Then These This Those Through To Under
Until Up Upwards Within And But So Or Nor Yet If When While Because Plus Minus
Article Section Chapter Page Episode Room Route Highway Level Year Day Week
""".split())

# Order matters: most specific first. Each rule only ever replaces the matched
# token, so surrounding words are never touched.
_TECH_RULES: list[tuple[re.Pattern, object]] = [
    # NeMo reads these as "a slash b", "I slash O".
    (re.compile(r"\bA/B\b"), "A B"),
    (re.compile(r"\bI/O\b"), "I O"),
    # NeMo verbalises "hp" as "GP" (measured). Spell it out first.
    (re.compile(r"(?<=\d)\s?hp\b"), " horsepower"),
    # Decimal glued to a magnitude/unit letter: 1.5M, 2.3B, 1.2L -> NeMo says "one dot five M".
    (re.compile(r"\b(\d+\.\d+)\s?([MBKL])\b"),
     lambda m: f"{m.group(1)} {_MAGNITUDE[m.group(2)]}"),
    # Ratings: 2.1/5, 7/10 -> "two point one out of five"
    (re.compile(r"\b(\d+(?:\.\d+)?)/(5|10)\b(?![/\d])"), lambda m: f"{m.group(1)} out of {m.group(2)}"),
    # Domains: Booking.com, packet.ai, X.org -> "Booking dot com"
    (re.compile(r"\b([A-Za-z][\w-]*)\.(com|ai|io|org|net|dev|co|app)\b"), r"\1 dot \2"),
    # GPT-4o / gpt-4o -> GPT four-oh (the "o" is "omni", said "oh")
    (re.compile(r"\b(GPT|gpt)-(\d)o\b"), lambda m: f"{m.group(1).upper()} {_ONES[int(m.group(2))]}-oh"),
    # x86-64 / x86_64 / amd64 / arm64 / aarch64
    (re.compile(r"\bx86[-_]64\b"), "x eighty-six sixty-four"),
    (re.compile(r"\bx86\b"), "x eighty-six"),
    (re.compile(r"\b(amd|arm|aarch)64\b", re.I), lambda m: f"{m.group(1)} sixty-four"),
    # ratios that sum to 100: 80/20, 70/30 -> eighty twenty
    (re.compile(r"\b(\d{1,2})/(\d{1,2})\b(?=\s+(?:rule|split|principle|mix|ratio))"),
     lambda m: f"{_two(int(m.group(1)))} {_two(int(m.group(2)))}"),
    # multi-part versions: 6.12.5, 26.04.1, 1.0.16
    (re.compile(r"\b\d+\.\d+\.\d+(?:\.\d+)*\b"), _dotted_version),
    # Ubuntu releases: 24.04, 26.04 (YY.0M). A bare decimal like 3.5 is left to NeMo.
    (re.compile(r"(?<![\d$.])\b(\d{2})\.(0[1-9]|1[0-2])\b(?!\.\d|\s*%|\s*percent)"), _ubuntu_release),
    # lowercase identifiers: parakeet-tdt-0.6b-v2, canary-180m-flash, tdt_ctc-110m
    (re.compile(r"\b[a-z][a-z0-9]*(?:[-_][a-z0-9.]*[a-z0-9])+\b(?=[^\w-]|$)"),
     lambda m: _identifier(m) if re.search(r"\d", m.group(0)) else m.group(0)),
    # 4-digit model numbers with a letter suffix: 9950X, 7840U, 4090D
    (re.compile(r"\b(\d{4})([A-Z]{1,2})\b"), lambda m: f"{_model_number(m.group(1))} {m.group(2)}"),
    # letters+digits(+letters) product tokens: H100, R620, DDR5, MI300X, A10G, IP67, F1
    (re.compile(r"\b[A-Z]{1,4}\d{1,4}[A-Za-z]{0,2}\b"), _alnum_token),
    # digits + lowercase trim suffix: BMW 320i, 118d -> three twenty i
    (re.compile(r"\b(\d{3})([a-z]{1,2})\b"), lambda m: f"{_model_number(m.group(1))} {m.group(2)}"),
    # Name + bare 3-4 digit model number: Peugeot 208, Boeing 737, RTX 4090, Fiat 500.
    # NeMo would say "two hundred and eight". Years (19xx/20xx) and quantity
    # words ("About 250", "In 2015") are excluded via _NOT_A_NAME.
    (re.compile(r"\b([A-Z][A-Za-z]+) (\d{3}|(?!19|20)\d{4})\b(?![,.]\d)"),
     lambda m: m.group(0) if m.group(1) in _NOT_A_NAME
     else f"{m.group(1)} {_model_number(m.group(2))}"),
]

_MONTHS = ("january february march april may june july august september "
           "october november december").split()
# NeMo lowercases month names. Restore only those that were capitalised in the
# input (so "may" the verb is never capitalised).
_MONTH_RE = re.compile(r"\b(" + "|".join(_MONTHS) + r")\b")

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

_normalizer = None
_normalizer_failed = False
_lock = threading.Lock()


def _get_normalizer():
    global _normalizer, _normalizer_failed
    if _normalizer is not None or _normalizer_failed:
        return _normalizer
    with _lock:
        if _normalizer is not None or _normalizer_failed:
            return _normalizer
        try:
            from nemo_text_processing.text_normalization.normalize import Normalizer
            # Grammars are compiled into this dir at image build time
            # (modal_app/app_config.py); compiling from scratch takes minutes.
            cache = os.environ.get("NEMO_TN_CACHE_DIR", "/opt/nemo-tn-cache")
            _normalizer = Normalizer(input_case="cased", lang="en",
                                     cache_dir=cache if os.path.isdir(cache) else None)
        except Exception as e:  # pragma: no cover - environment dependent
            _normalizer_failed = True
            log.warning("NeMo TN unavailable (%s); rule pre-pass only", e)
            print(f"  [TN] NeMo text normaliser unavailable ({e}); rule pre-pass only")
    return _normalizer


def apply_tech_rules(text: str) -> str:
    for pattern, repl in _TECH_RULES:
        text = pattern.sub(repl, text)
    return text


def _restore_months(original: str, normalised: str) -> str:
    capitalised = {m.lower() for m in re.findall(r"\b(" + "|".join(x.capitalize() for x in _MONTHS) + r")\b", original)}
    if not capitalised:
        return normalised
    return _MONTH_RE.sub(lambda m: m.group(1).capitalize() if m.group(1) in capitalised else m.group(1), normalised)


def _normalise_sentence(sentence: str) -> str:
    if not _NEEDS_TN.search(sentence):
        return sentence
    out = apply_tech_rules(sentence)
    if _NEEDS_TN.search(out):
        nemo = _get_normalizer()
        if nemo is not None:
            try:
                out = nemo.normalize(out, punct_post_process=True)
            except Exception as e:  # pragma: no cover
                print(f"  [TN] NeMo failed on {sentence[:60]!r}: {e}")
    return _restore_months(sentence, out)


def residual_tokens(text: str) -> list[str]:
    """Tokens a TTS engine still cannot read literally."""
    return _RESIDUAL.findall(text)


def normalize_for_tts(text: str) -> str:
    """Written -> spoken form. Sentences with no digit/symbol are untouched."""
    if not text or os.environ.get("TTS_TN", "1") != "1" or not _NEEDS_TN.search(text):
        return text
    return " ".join(_normalise_sentence(s) for s in _SENT_SPLIT.split(text))


def normalize_script_segments(segments: list[dict]) -> tuple[list[dict], dict]:
    """Apply normalize_for_tts to each segment's text; return (segments, stats)."""
    changed, residual = 0, []
    out = []
    for seg in segments:
        new = dict(seg)
        src = seg.get("text") or ""
        new["text"] = normalize_for_tts(src)
        if new["text"] != src:
            changed += 1
        residual.extend(residual_tokens(new["text"]))
        out.append(new)
    stats = {"segments_changed": changed, "residual": residual[:50]}
    if os.environ.get("TTS_TN", "1") == "1":
        print(f"  [TN] normalised {changed}/{len(segments)} segments"
              + (f"; residual unspeakable tokens: {residual[:20]}" if residual else ""))
    return out, stats
