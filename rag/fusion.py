"""Reciprocal rank fusion: join ranked lists using positions only, not scores."""


def fused_scores(lists, k=60):
    scores = {}
    for ranked in lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0) + 1 / (k + rank)
    return scores


def fuse(lists, k=60):
    scores = fused_scores(lists, k)
    return sorted(scores, key=lambda item: -scores[item])
