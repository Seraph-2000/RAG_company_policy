def confidence_from_scores(results):
    """
    Simple confidence proxy based on top retrieval score.
    Lower FAISS distance → higher confidence.
    """
    if not results:
        return 0.0
    return round(1 / (1 + results[0]["score"]), 3)
