"""Rule-pass tests that run without NeMo installed (cases from docs/2026-10-15-tts-text-normalisation.md)."""
from tts_text_normalisation import apply_tech_rules, normalise

def test_plain_dialogue_untouched():
    s = "Corn: I think that's exactly right, Herman."
    assert normalise(s) == s

def test_version_not_read_as_date():
    assert "april" not in apply_tech_rules("Upgrade to 26.04.1 tonight.").lower()

def test_model_number_not_thousands():
    assert "thousand" not in apply_tech_rules("The 9950X is fast.").lower()
