"""Unit tests for evaluation metrics."""
import pytest
from evaluation.metrics import (
    exact_match, token_f1, hits_at_k, mean_reciprocal_rank, rouge_l, bleu4
)


def test_exact_match_correct():
    assert exact_match("The Dark Knight", ["the dark knight"]) == 1.0


def test_exact_match_wrong():
    assert exact_match("Batman Begins", ["The Dark Knight"]) == 0.0


def test_exact_match_multiple_gold():
    assert exact_match("batman", ["batman", "dark knight"]) == 1.0


def test_exact_match_normalisation():
    assert exact_match("The Dark Knight!", ["dark knight"]) == 1.0


def test_token_f1_perfect():
    assert token_f1("christopher nolan", ["christopher nolan"]) == 1.0


def test_token_f1_partial():
    score = token_f1("christopher nolan directed", ["christopher nolan"])
    assert 0 < score < 1


def test_token_f1_zero():
    assert token_f1("batman", ["superman"]) == 0.0


def test_hits_at_1():
    ranked = ["wrong", "correct", "also wrong"]
    golds = ["correct"]
    assert hits_at_k(ranked, golds, k=1) == 0.0
    assert hits_at_k(ranked, golds, k=2) == 1.0


def test_hits_at_3():
    ranked = ["a", "b", "correct"]
    assert hits_at_k(ranked, ["correct"], k=3) == 1.0
    assert hits_at_k(ranked, ["correct"], k=2) == 0.0


def test_mrr():
    ranked = ["wrong", "correct"]
    assert mean_reciprocal_rank(ranked, ["correct"]) == 0.5


def test_mrr_not_found():
    assert mean_reciprocal_rank(["wrong"], ["correct"]) == 0.0


def test_rouge_l():
    score = rouge_l("christopher nolan", ["christopher nolan"])
    assert score > 0.9


def test_rouge_l_partial():
    score = rouge_l("nolan", ["christopher nolan"])
    assert 0 < score < 1


def test_bleu4_perfect():
    score = bleu4("the cat sat on the mat", ["the cat sat on the mat"])
    assert score > 0.9
