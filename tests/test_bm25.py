import math

from rag.bm25 import BM25, words


def test_words_keep_amounts_whole_and_split_hyphens():
    assert words("V-CIP limit of ₹50,000. KYC!") == ["v", "cip", "limit", "of", "50,000", "kyc"]


def test_score_matches_a_hand_calculation():
    index = BM25(["money mule", "money money account opening"], k1=1.5, b=0.75)
    # "mule" is in 1 of 2 texts; that text has 2 words and the average is 3.
    rarity = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    expected = rarity * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * 2 / 3))
    assert math.isclose(index.scores("mule")[0], expected)
    assert index.scores("mule")[1] == 0


def test_rare_words_count_more_than_common_ones():
    index = BM25(["bank mule", "bank account", "bank branch"])
    assert index.scores("mule")[0] > index.scores("bank")[0]


def test_ranking_leaves_out_texts_with_no_matching_word():
    assert BM25(["bank account", "money mule", "mule mule money"]).rank("mule") == [2, 1]
    assert BM25(["bank account"]).rank("zebra") == []


def test_an_empty_collection_returns_nothing():
    assert BM25([]).rank("mule") == []
