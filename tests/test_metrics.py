import pytest

from vidsearch.eval.metrics import first_correct_rank, mean_reciprocal_rank, recall_at_k


def test_first_correct_rank():
    assert first_correct_rank(["a", "b", "c"], ["a"]) == 1
    assert first_correct_rank(["a", "b", "c"], ["c", "b"]) == 2  # best of several correct
    assert first_correct_rank(["a", "b"], ["z"]) is None


def test_recall_at_k():
    ranks = [1, 2, 4, None]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 3) == 0.5
    assert recall_at_k(ranks, 10) == 0.75


def test_mrr():
    assert mean_reciprocal_rank([1, 2, None]) == pytest.approx((1 + 0.5 + 0) / 3)