from app.services.embeddings import embed_documents
from app.retrieval.similarity import cosine_similarity


def test_semantic_similarity():

    sentences = [
        "LSTM neural networks detect eavesdropping attacks.",
        "Deep learning identifies wireless security threats.",
        "How to cook Italian pasta at home.",
    ]

    vectors = embed_documents(sentences)

    related_score = cosine_similarity(
        vectors[0], vectors[1]
    )

    unrelated_score = cosine_similarity(
        vectors[0], vectors[2]
    )

    print("\n===== SEMANTIC SIMILARITY TEST =====")

    print("Vector dimensions:", len(vectors[0]))

    print("Related sentences:", related_score)

    print("Unrelated sentences:", unrelated_score)

    assert len(vectors) == 3

    assert all(len(vector) == 384 for vector in vectors)

    assert related_score > unrelated_score