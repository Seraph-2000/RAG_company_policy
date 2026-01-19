def is_answer_supported(answer: str, context_chunks: list) -> bool:
    """
    Placeholder for hallucination evaluation.
    Later: NLI / entailment / LLM-as-judge
    """
    return any(answer.lower() in chunk.lower() for chunk in context_chunks)
