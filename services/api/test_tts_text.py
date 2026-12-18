import pytest

from tts_text import prepare_tts_text


def test_long_sentence_is_split_to_prevent_overlong_tts_inputs():
    chunks = prepare_tts_text("one two three four five six seven eight nine ten eleven twelve thirteen.")
    assert chunks == ["one two three four five six seven eight nine ten eleven twelve", "thirteen"]


def test_amount_is_spelled_to_avoid_digit_pronunciation_errors():
    assert prepare_tts_text("25 lakh chahiye") == ["twenty five lakh chahiye"]


def test_percent_symbol_is_removed_and_expanded_to_spoken_word():
    assert prepare_tts_text("Rate 8% hai") == ["Rate eight percent hai"]


def test_emi_is_expanded_for_letter_by_letter_pronunciation():
    assert prepare_tts_text("EMI kitni hai?") == ["E M I kitni hai"]


def test_punctuation_is_removed_after_sentence_split():
    assert prepare_tts_text("Namaste! Loan chahiye.") == ["Namaste", "Loan chahiye"]


def test_devanagari_text_is_preserved():
    assert prepare_tts_text("मुझे 25 लाख चाहिए।") == ["मुझे twenty five lakh चाहिए"]


def test_zero_word_limit_fails_loud():
    with pytest.raises(ValueError):
        prepare_tts_text("hello", max_words=0)
