from run import accuracy_rows, median, normalize, percentile95, score_reference
from jiwer import cer, wer


def test_wer_known_string_counts_word_substitution():
    assert wer(normalize("one two three"), normalize("one too three")) == 1 / 3


def test_normalization_lowercases_removes_punctuation_and_keeps_digits():
    assert normalize("Loan 25, LAKH! 8.5%.") == "loan 25 lakh 8 5"


def test_median_ttfa_uses_middle_sample():
    assert median([0.3, 0.1, 0.2]) == 0.2


def test_cer_is_available_for_spelling_cross_check():
    assert cer(normalize("kitna"), normalize("kitnaa")) > 0


def test_p95_uses_nearest_rank_value():
    assert percentile95([1, 2, 3, 4, 5]) == 5


def test_unverified_circular_reference_never_gets_or_contributes_perfect_wer():
    row = {"verified": "no", "wer": score_reference("same words", "same words", "no")[0],
           "cer": score_reference("same words", "same words", "no")[1]}
    assert row["wer"] == "n/a (unverified reference)"
    assert row["cer"] == "n/a (unverified reference)"
    assert accuracy_rows([row]) == []
