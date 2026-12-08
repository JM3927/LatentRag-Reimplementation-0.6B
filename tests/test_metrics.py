"""How the authors' metrics (src/utils.py) score answers, pinned so the README's definitions stay true."""
from utils import calculate_cover_em_score, calculate_em_score, calculate_f1_score, calculate_search_success_score


def test_exact_match_normalizes_case_punctuation_and_articles():
    assert calculate_em_score(["James Brown"], "the james brown.") == 1.0
    assert calculate_em_score(["James Brown"], "Brown.") == 0.0
    assert calculate_f1_score(["James Brown"], "Brown.") == 2 / 3


def test_search_success_is_a_substring_match_over_every_retrieved_passage():
    # any passage, from any step, containing a gold answer as a substring after normalization
    assert calculate_search_success_score(["Paris"], ["Berlin is big", "Lyon and Paris"])
    # so short answers match inside other words: "no" in "know", "yes" in "eyes"
    assert calculate_search_success_score(["no"], ["I know nothing"])
    assert calculate_search_success_score(["yes"], ["her eyes"])


def test_cover_em_is_also_a_substring_match():
    assert calculate_cover_em_score(["no"], "I know") == 1.0   # long answers get credit easily
