"""Written-to-spoken text normalisation for TTS. See README.md."""
from .normalise import normalize_for_tts, normalize_script_segments, residual_tokens, apply_tech_rules
from .pronunciation import normalize_text as pronunciation_pass

def normalise(text: str) -> str:
    """Full pass: numbers/symbols (rules + NeMo), then pronunciation overrides and contractions."""
    return pronunciation_pass(normalize_for_tts(text))

__all__ = ["normalise", "normalize_for_tts", "normalize_script_segments", "residual_tokens",
           "apply_tech_rules", "pronunciation_pass"]
