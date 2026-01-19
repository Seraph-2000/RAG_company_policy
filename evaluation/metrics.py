def hallucination_rate(results):
    """
    results: list of booleans (True = supported, False = hallucinated)
    """
    if not results:
        return 0.0

    hallucinations = results.count(False)
    return round(hallucinations / len(results), 3)
