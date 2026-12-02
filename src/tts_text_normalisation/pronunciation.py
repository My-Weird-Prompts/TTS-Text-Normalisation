"""
TTS text normalization for the dialogue pipeline.

Acronym/initialism phonetic spell-out was REMOVED 2026-06-09. The previous
approach replaced registered initialisms with phonetic letter names
(e.g. "AWS" -> "ay double-you ess", "URL" -> "you are el"). Because several
letter names are homographs of common function words ("U"->"you", "R"->"are",
"Y"->"why", "C"->"see", "I"->"eye"), Chatterbox rendered the result with
sentence-like prosody — "URL" came out sounding like the phrase "you are el"
rather than the letters U-R-L. It sounded ridiculous and was worse than the
problem it solved. Earlier still we tried period-separated forms ("A. W. S.")
which produced long staccato pauses. Both are gone.

Current behaviour: acronyms and ALLCAPS tokens pass through UNTOUCHED. Chatterbox
handles short letter-runs acceptably on its own, and any residual mispronunciation
is better fixed with a targeted whole-word override below than with a blanket
letter-spelling rule that mangles the common case.

PRONUNCIATION_OVERRIDES is the place to fix a SPECIFIC word/token that Chatterbox
says wrong — a brand name, a loanword, a coined term. It is a plain whole-token,
case-insensitive text substitution (NOT letter-spelling). Keep it small and only
add an entry once production confirms the token is actually mispronounced.

CONTRACTION PASS (added 2026-07-20): script models frequently emit stiff full
forms ("it is remarkable", "do not forget") that read fine on paper but sound
robotic when spoken. A conservative regex pass contracts them just before TTS.
Safety rules baked into the patterns:
  * ALLCAPS emphasis passes through untouched ("do NOT", "IT IS WHAT IT IS").
  * A contraction only fires when another word follows — clause-final verbs
    are never touched ("leave it as it is.", "he did not, however, ...").
  * BE/am/will contractions are suppressed before a lone trailing adverb at a
    clause boundary ("that's just how it is now." stays uncontracted).
  * "who I am" is excluded (free relatives: "who I'm as a person" is broken).
Kill switch: set TTS_CONTRACTIONS=0 to disable without a redeploy rollback.
"""

from __future__ import annotations

import os
import json
import re
from pathlib import Path

# Whole-token, case-insensitive replacements for genuine mispronunciations.
# Key: token as it appears in the script (matched on word boundaries).
# Value: respelling Chatterbox reads correctly.
# Example: {"GIF": "jiff", "kubectl": "cube control"}
# Empty by default — do not add speculative entries.
PRONUNCIATION_OVERRIDES: dict[str, str] = {}


# Pre-compiled alternation of override keys, longest-first so multi-word keys
# win over their prefixes. Rebuilt only at import time.
def _compile_overrides(overrides: dict[str, str]) -> re.Pattern | None:
    if not overrides:
        return None
    keys = sorted(overrides, key=len, reverse=True)
    alternation = "|".join(re.escape(k) for k in keys)
    return re.compile(rf"\b(?:{alternation})\b", re.IGNORECASE)


_OVERRIDE_RE = _compile_overrides(PRONUNCIATION_OVERRIDES)
# Case-insensitive lookup table.
_OVERRIDE_LOOKUP = {k.lower(): v for k, v in PRONUNCIATION_OVERRIDES.items()}

# Hebrew/Israeli term respellings (2026-11-20). Each one passed the code-switch ASR (Sabich) in both Herman's
# and Corn's live OmniVoice adapters while the original spelling did not. Data and method:
# hebrew_respellings.json and planning/research/tts-landscape-2026-11/pronunciation-sweep-2026-11-20/.
# Kill switch: TTS_HEBREW_RESPELL=0.
_HEBREW_FILE = Path(__file__).with_name("hebrew_respellings.json")
HEBREW_RESPELLINGS: dict[str, str] = (
    json.loads(_HEBREW_FILE.read_text(encoding="utf-8"))["respellings"] if _HEBREW_FILE.exists() else {})
_HEBREW_RE = _compile_overrides(HEBREW_RESPELLINGS)
_HEBREW_LOOKUP = {k.lower(): v for k, v in HEBREW_RESPELLINGS.items()}


def apply_hebrew_respellings(text: str, speaker: str = "") -> str:
    """Swap known Hebrew terms for their verified respellings, except in Daniel's turns."""
    if (_HEBREW_RE is None or not text or speaker.lower().startswith("daniel")
            or os.environ.get("TTS_HEBREW_RESPELL", "1") == "0"):
        return text
    return _HEBREW_RE.sub(lambda m: _HEBREW_LOOKUP.get(m.group(0).lower(), m.group(0)), text)


# ---------------------------------------------------------------------------
# Dialogue contraction pass
# ---------------------------------------------------------------------------

# Must be followed by another word — never contract a clause-final verb
# ("leave it as it is.", "he did not, however, ...").
_FOLLOWED_BY_WORD = r"(?=\s+[A-Za-z])"
# Suppress before a lone trailing adverb that ends the clause
# ("...how it is now." / "...who I am today,").
_NO_TRAILING_ADVERB = (
    r"(?!\s+(?:now|today|tonight|anymore|currently|lately|though|anyway|too)"
    r"[.,;:!?…—])"
)
# Suppress before a bare conjunction — catches clause-final copulas in free
# relatives ("regardless of how old you are or what you look like").
_NO_CONJUNCTION = r"(?!\s+(?:or|and|but|nor)\b)"
_BE_GUARD = _FOLLOWED_BY_WORD + _NO_TRAILING_ADVERB + _NO_CONJUNCTION

# have/has contract ONLY in perfect tense — followed by a participle or a
# pre-participle adverb. This excludes obligation ("I have to ask") and
# possession ("it has a tiny coastline"), which regex can't otherwise tell
# apart. Any -ed word after have/has is a participle by construction; the
# blocklist removes the double-e nouns that end in "eed".
_PERFECT_NEXT = (
    r"(?=\s+(?:(?!(?:need|indeed|speed|breed|greed|feed|seed|deed|creed|bleed)\b)\w+ed"
    r"|been|seen|heard|done|gone|got|gotten|had|made|taken|come|become|found"
    r"|thought|said|told|known|spent|lost|won|built|written|spoken|read|left"
    r"|kept|held|felt|put|set|run|grown|shown|given|never|ever|already|always"
    r"|just|finally|actually|really|only|barely|hardly|long)\b)"
)

# (pattern, replacement) pairs. Case forms are explicit so ALLCAPS emphasis
# is never touched. Negations run first so "it is not" → "it isn't".
_CONTRACTION_RULES: list[tuple[str, str]] = []


def _both_cases(word: str) -> tuple[str, ...]:
    return (word,) if word == "I" else (word, word.capitalize())


_NEGATIONS = [
    ("is", "isn't"), ("are", "aren't"), ("was", "wasn't"), ("were", "weren't"),
    ("do", "don't"), ("does", "doesn't"), ("did", "didn't"),
    ("has", "hasn't"), ("have", "haven't"), ("had", "hadn't"),
    ("would", "wouldn't"), ("should", "shouldn't"), ("could", "couldn't"),
]
for _verb, _contracted in _NEGATIONS:
    for _v, _c in ((_verb, _contracted), (_verb.capitalize(), _contracted.capitalize())):
        _CONTRACTION_RULES.append((rf"\b{_v} not\b{_FOLLOWED_BY_WORD}", _c))
for _v, _c in (("will not", "won't"), ("Will not", "Won't"),
               ("must not", "mustn't"), ("Must not", "Mustn't"),
               ("cannot", "can't"), ("Cannot", "Can't"),
               ("can not", "can't"), ("Can not", "Can't")):
    _CONTRACTION_RULES.append((rf"\b{_v}\b{_FOLLOWED_BY_WORD}", _c))

# Daniel, 2026-10-23: wh-questions and indefinite pronouns were reaching TTS
# stiff ("How is that possible?", "Nobody is").
for _subj in ("it", "that", "there", "here", "what", "he", "she", "who",
              "where", "how", "when", "why", "everyone", "everybody", "everything",
              "someone", "somebody", "something", "nobody", "nothing"):
    for _s in _both_cases(_subj):
        _CONTRACTION_RULES.append((rf"\b{_s} is\b{_BE_GUARD}", f"{_s}'s"))

for _subj in ("you", "we", "they"):
    for _s in _both_cases(_subj):
        _CONTRACTION_RULES.append((rf"\b{_s} are\b{_BE_GUARD}", f"{_s}'re"))

for _subj in ("I", "you", "we", "they", "it", "he", "she"):
    for _s in _both_cases(_subj):
        _CONTRACTION_RULES.append((rf"\b{_s} will\b{_BE_GUARD}", f"{_s}'ll"))
        _CONTRACTION_RULES.append((rf"\b{_s} would\b{_BE_GUARD}", f"{_s}'d"))
# 'll only for these: "what'd"/"that'd" read as "what did" and garble questions
# ("What would you have done" must not become "What'd you've done").
for _subj in ("that", "there", "who", "what"):
    for _s in _both_cases(_subj):
        _CONTRACTION_RULES.append((rf"\b{_s} will\b{_BE_GUARD}", f"{_s}'ll"))

# Perfect-tense have/has (see _PERFECT_NEXT above).
# Not after an inverted modal: "would you have done" stays ("would you've" is
# not speech).
_NO_MODAL_BEFORE = "".join(f"(?<!{m} )" for m in
                           ("would", "could", "should", "might", "must", "will", "Would",
                            "Could", "Should", "Might", "Must", "Will"))
for _subj in ("I", "you", "we", "they"):
    for _s in _both_cases(_subj):
        _CONTRACTION_RULES.append((rf"{_NO_MODAL_BEFORE}\b{_s} have\b{_PERFECT_NEXT}", f"{_s}'ve"))
for _subj in ("it", "that", "there", "he", "she", "who"):
    for _s in _both_cases(_subj):
        _CONTRACTION_RULES.append((rf"\b{_s} has\b{_PERFECT_NEXT}", f"{_s}'s"))
# Modal + have ("would have been" → "would've been") — perfect by definition,
# but the guard still blocks main-verb have ("the impact this would have on X").
for _modal in ("would", "could", "should", "might", "must"):
    for _m in _both_cases(_modal):
        _CONTRACTION_RULES.append((rf"\b{_m} have\b{_PERFECT_NEXT}", f"{_m}'ve"))

# Hortative "let us start" → "let's start". Fuzzier since 2026-10-23 (Daniel):
# it also fires before an aside ("Let us, for a second, ...") and on "let us not".
# Never where "let" means "allow": "let us know / in / out / down / off / through
# / have / use / help / keep / borrow", and never clause-final ("So let us.").
_LET_ALLOW = r"(?:know|in|out|down|off|through|have|use|help|keep|borrow|stay|pass)"
for _l in ("let us", "Let us"):
    _CONTRACTION_RULES.append(
        (rf"\b{_l}\b(?!\s+{_LET_ALLOW}\b)(?=\s*,|\s+[A-Za-z])", _l.split()[0] + "'s")
    )

# "who I am" excluded — free relatives break under contraction.
_CONTRACTION_RULES.append((rf"(?<![Ww]ho )\bI am\b{_BE_GUARD}", "I'm"))

_COMPILED_CONTRACTIONS = [(re.compile(p), r) for p, r in _CONTRACTION_RULES]


def apply_contractions(text: str) -> str:
    """Contract stiff full forms so dialogue sounds spoken, not written."""
    if not text or os.environ.get("TTS_CONTRACTIONS", "1") != "1":
        return text
    for pattern, replacement in _COMPILED_CONTRACTIONS:
        text = pattern.sub(replacement, text)
    return text


def normalize_text(text: str, speaker: str = "") -> str:
    """Contract stiff dialogue, then apply Hebrew respellings and whole-token pronunciation overrides."""
    if not text:
        return text

    text = apply_contractions(text)
    text = apply_hebrew_respellings(text, speaker)

    if _OVERRIDE_RE is None:
        return text

    def _replace(match: re.Match) -> str:
        return _OVERRIDE_LOOKUP.get(match.group(0).lower(), match.group(0))

    return _OVERRIDE_RE.sub(_replace, text)
