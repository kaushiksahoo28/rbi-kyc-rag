"""BM25: score texts by the words they share with the question."""
import math
import re
from collections import Counter


def words(text):
    """Lower-case words. Amounts such as 50,000 stay in one piece."""
    return re.findall(r"\d+(?:[.,]\d+)*|\w+", text.lower())


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(words(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(texts) if texts else 0
        self.containing = Counter(w for c in self.counts for w in c)

    def rarity(self, word):
        n = self.containing[word]
        return math.log(1 + (len(self.counts) - n + 0.5) / (n + 0.5))

    def scores(self, question):
        result = [0.0] * len(self.counts)
        for word in words(question):
            rarity = self.rarity(word)
            for i, count in enumerate(self.counts):
                times = count[word]
                if times:
                    # Repeats help less each time, and long texts are marked down.
                    size = 1 - self.b + self.b * self.lengths[i] / self.average
                    result[i] += rarity * times * (self.k1 + 1) / (times + self.k1 * size)
        return result

    def rank(self, question):
        """Positions of the matching texts, best first."""
        scores = self.scores(question)
        return sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])
