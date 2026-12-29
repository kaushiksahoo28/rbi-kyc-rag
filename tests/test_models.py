"""These run the real models. Get them first with: python -m rag.models"""
import numpy as np
import pytest

from rag.models import QUESTION_INSTRUCTION, Embedder, Reranker, missing_files, split_long

if missing_files():
    pytest.skip("models not downloaded: python -m rag.models", allow_module_level=True)


@pytest.fixture(scope="module")
def embedder():
    return Embedder()


def test_embedding_matches_a_published_reference(embedder):
    # Reference values for "hello world" from Qdrant fastembed's own test for bge-small-en-v1.5.
    published = [0.01522374, -0.02271799, 0.00860278, -0.07424029, 0.00386434]
    assert np.allclose(embedder.passages(["hello world"])[0, :5], published, atol=1e-3)


def test_vectors_have_length_one(embedder):
    vectors = embedder.passages(["money mule", "a much longer sentence about opening bank accounts"])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert np.isclose(np.linalg.norm(embedder.question("money mule")), 1)


def test_only_the_question_gets_the_instruction(embedder):
    assert QUESTION_INSTRUCTION == "Represent this sentence for searching relevant passages: "
    question = embedder.question("money mule")
    assert np.allclose(question, embedder.passages([QUESTION_INSTRUCTION + "money mule"])[0], atol=1e-5)
    assert not np.allclose(question, embedder.passages(["money mule"])[0], atol=1e-2)


def test_padding_in_a_batch_does_not_change_a_vector(embedder):
    alone = embedder.passages(["money mule"])[0]
    batched = embedder.passages(["money mule", "account " * 200])[0]
    assert np.allclose(alone, batched, atol=1e-4)


def test_long_text_is_split_into_pieces_that_fit_and_keep_every_word(embedder):
    body = " ".join(f"word{i}" for i in range(600))
    pieces = split_long("Heading", body, embedder.count_tokens)
    assert len(pieces) > 1
    assert all(p.startswith("Heading ") and embedder.count_tokens(p) <= 512 for p in pieces)
    assert {w for p in pieces for w in p.split()} == {"Heading", *body.split()}
    assert split_long("Heading", "short", embedder.count_tokens) == ["Heading short"]


def test_reranker_matches_the_models_published_scores():
    # From the model page. Published at low precision, in steps of about 0.06.
    question = "Which planet is known as the Red Planet?"
    passages = [
        "Venus is often called Earth's twin because of its similar size and proximity.",
        "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
        "Jupiter, the largest planet in our solar system, has a prominent red spot.",
        "Saturn, famous for its rings, is sometimes mistaken for the Red Planet.",
    ]
    assert np.allclose(Reranker().scores(question, passages), [6.59375, 10.5, 8.5625, 10.0], atol=0.07)
