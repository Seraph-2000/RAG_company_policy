def grounded_prompt(query, context_chunks):
    context = "\n\n".join(context_chunks)
    return f"""
Use ONLY the context below to answer the question.
If the answer is not explicitly stated, say "The policy does not specify this."

Context:
{context}

Question: {query}

Answer:
"""
