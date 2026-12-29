import math

from rag.fusion import fuse, fused_scores


def test_scores_are_one_over_sixty_plus_rank():
    scores = fused_scores([["a", "b"], ["b"]])
    assert math.isclose(scores["a"], 1 / 61)
    assert math.isclose(scores["b"], 1 / 62 + 1 / 61)


def test_found_by_both_beats_top_of_one_list():
    assert fuse([["a", "b"], ["c", "b"]])[0] == "b"


def test_ties_keep_the_first_lists_order():
    assert fuse([["a"], ["c"]]) == ["a", "c"]
