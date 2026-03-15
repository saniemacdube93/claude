"""
Evaluation Metrics
------------------
Standard NLP and QA evaluation metrics used in the paper.

Metrics implemented:
  - Exact Match (EM)              : standard for extractive QA
  - Token-level F1                : SQuAD-style token overlap
  - Hits@K                        : ranking metric for KG QA
  - MRR (Mean Reciprocal Rank)    : ranking metric
  - BLEU-4                        : generative QA
  - ROUGE-L                       : generative QA (longest common subsequence)
  - Source Attribution Accuracy   : novel contribution — measures which
                                    knowledge source the model correctly
                                    attributed the answer to
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import List, Optional

import numpy as np


# ── String normalisation ──────────────────────────────────────────────────────

def _normalise(text: str) -> str:
    """Lowercase, strip punctuation and articles — matches SQuAD eval."""
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = " ".join(text.split())
    return text


def _best_match_gold(prediction: str, gold_answers: List[str]):
    """Apply a metric over all gold answers and return the best score."""
    if not gold_answers:
        return 0.0
    pred_norm = _normalise(prediction)
    return max(_normalise(g) == pred_norm for g in gold_answers)


# ── Core metrics ──────────────────────────────────────────────────────────────

def exact_match(prediction: str, gold_answers: List[str]) -> float:
    """
    Exact Match: 1 if prediction matches any gold answer (after normalisation).

    Parameters
    ----------
    prediction   : model output string
    gold_answers : list of acceptable gold strings

    Returns 1.0 or 0.0
    """
    pred_norm = _normalise(prediction)
    return float(any(_normalise(g) == pred_norm for g in gold_answers))


def token_f1(prediction: str, gold_answers: List[str]) -> float:
    """
    Token-level F1: harmonic mean of token precision and recall.
    Computes against each gold answer and returns the maximum.

    Follows SQuAD official evaluation script.
    """
    def _f1_single(pred: str, gold: str) -> float:
        pred_tokens = _normalise(pred).split()
        gold_tokens = _normalise(gold).split()
        common = Counter(pred_tokens) & Counter(gold_tokens)
        n_common = sum(common.values())
        if n_common == 0:
            return 0.0
        precision = n_common / len(pred_tokens)
        recall = n_common / len(gold_tokens)
        return 2 * precision * recall / (precision + recall)

    return max(_f1_single(prediction, g) for g in gold_answers) if gold_answers else 0.0


def hits_at_k(ranked_answers: List[str], gold_answers: List[str], k: int = 1) -> float:
    """
    Hits@K: 1 if any gold answer appears in the top-k ranked predictions.

    Parameters
    ----------
    ranked_answers : model predictions in ranked order (most confident first)
    gold_answers   : list of acceptable gold strings
    k              : cutoff

    Returns 1.0 or 0.0
    """
    gold_norm = {_normalise(g) for g in gold_answers}
    for ans in ranked_answers[:k]:
        if _normalise(ans) in gold_norm:
            return 1.0
    return 0.0


def mean_reciprocal_rank(ranked_answers: List[str], gold_answers: List[str]) -> float:
    """
    MRR: 1 / rank of the first correct answer in the ranked list.
    Returns 0.0 if no correct answer is in the list.
    """
    gold_norm = {_normalise(g) for g in gold_answers}
    for rank, ans in enumerate(ranked_answers, start=1):
        if _normalise(ans) in gold_norm:
            return 1.0 / rank
    return 0.0


def bleu4(prediction: str, gold_answers: List[str]) -> float:
    """
    BLEU-4: corpus-level 4-gram precision with brevity penalty.
    Uses sacrebleu for implementation consistency.
    """
    try:
        import sacrebleu
        refs = [[g] for g in gold_answers]
        result = sacrebleu.corpus_bleu([prediction], refs)
        return result.score / 100.0    # sacrebleu returns 0–100
    except ImportError:
        return _bleu4_simple(prediction, gold_answers)


def _bleu4_simple(prediction: str, gold_answers: List[str]) -> float:
    """Fallback BLEU-4 without sacrebleu."""
    import math
    pred_tokens = _normalise(prediction).split()
    if not pred_tokens:
        return 0.0

    scores = []
    for gold in gold_answers:
        gold_tokens = _normalise(gold).split()
        score = 1.0
        for n in range(1, 5):
            pred_ngrams = Counter(
                tuple(pred_tokens[i:i+n]) for i in range(len(pred_tokens)-n+1)
            )
            gold_ngrams = Counter(
                tuple(gold_tokens[i:i+n]) for i in range(len(gold_tokens)-n+1)
            )
            common = sum((pred_ngrams & gold_ngrams).values())
            total = sum(pred_ngrams.values())
            score *= (common / total) if total > 0 else 0
        scores.append(score ** 0.25)

    return max(scores) if scores else 0.0


def rouge_l(prediction: str, gold_answers: List[str]) -> float:
    """
    ROUGE-L: F1 based on Longest Common Subsequence.
    """
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        best = 0.0
        for gold in gold_answers:
            score = scorer.score(gold, prediction)
            best = max(best, score["rougeL"].fmeasure)
        return best
    except ImportError:
        return _rouge_l_simple(prediction, gold_answers)


def _rouge_l_simple(prediction: str, gold_answers: List[str]) -> float:
    """Fallback ROUGE-L without rouge_score package."""
    def _lcs(a, b):
        m, n = len(a), len(b)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                dp[i][j] = dp[i-1][j-1] + 1 if a[i-1] == b[j-1] else max(dp[i-1][j], dp[i][j-1])
        return dp[m][n]

    pred_tok = _normalise(prediction).split()
    best = 0.0
    for gold in gold_answers:
        gold_tok = _normalise(gold).split()
        lcs_len = _lcs(pred_tok, gold_tok)
        if not pred_tok or not gold_tok:
            continue
        p = lcs_len / len(pred_tok)
        r = lcs_len / len(gold_tok)
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        best = max(best, f1)
    return best


def source_attribution_accuracy(
    attributed_sources: List[str], correct_source: str
) -> float:
    """
    Novel metric: whether the model correctly identifies which knowledge source
    contains the answer.

    Parameters
    ----------
    attributed_sources : list of source tags from model output (e.g. ["kg", "text"])
    correct_source     : ground-truth source ("text" | "kg" | "table" | "combined")

    Returns 1.0 if correct_source is in attributed_sources, else 0.0.
    """
    if not attributed_sources or not correct_source:
        return 0.0
    return float(correct_source.lower() in [s.lower() for s in attributed_sources])


# ── Aggregation utilities ─────────────────────────────────────────────────────

def compute_all_metrics(
    predictions: List[str],
    gold_answers_list: List[List[str]],
    ranked_answers_list: Optional[List[List[str]]] = None,
) -> dict:
    """
    Compute all metrics over a list of predictions and gold answers.

    Returns a dict with mean scores for all metrics.
    """
    assert len(predictions) == len(gold_answers_list)
    n = len(predictions)

    em_scores = []
    f1_scores = []
    hits1_scores = []
    hits3_scores = []
    mrr_scores = []
    bleu_scores = []
    rouge_scores = []

    for i, (pred, golds) in enumerate(zip(predictions, gold_answers_list)):
        em_scores.append(exact_match(pred, golds))
        f1_scores.append(token_f1(pred, golds))
        bleu_scores.append(bleu4(pred, golds))
        rouge_scores.append(rouge_l(pred, golds))

        if ranked_answers_list is not None:
            ranked = ranked_answers_list[i]
            hits1_scores.append(hits_at_k(ranked, golds, k=1))
            hits3_scores.append(hits_at_k(ranked, golds, k=3))
            mrr_scores.append(mean_reciprocal_rank(ranked, golds))

    results = {
        "EM": float(np.mean(em_scores)),
        "F1": float(np.mean(f1_scores)),
        "BLEU-4": float(np.mean(bleu_scores)),
        "ROUGE-L": float(np.mean(rouge_scores)),
        "n_samples": n,
    }
    if ranked_answers_list is not None:
        results.update({
            "Hits@1": float(np.mean(hits1_scores)),
            "Hits@3": float(np.mean(hits3_scores)),
            "MRR": float(np.mean(mrr_scores)),
        })
    return results
