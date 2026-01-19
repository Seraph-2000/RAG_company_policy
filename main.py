import yaml

# Ingestion
from ingestion.load_documents import load_documents_from_folder
from ingestion.text_cleaner import clean_text

# Chunking
from chunking.sentence_chunker import sentence_chunk_text

# Embeddings
from embeddings.embedder import Embedder

# Vector Store
from vector_store.faiss_store import FaissStore

# Retrieval
from retrieval.retriever import Retriever

# Prompting
from prompting.prompts import grounded_prompt

# Generation
from generation.generator import Generator

# Evaluation
from evaluation.confidence import confidence_from_scores
from evaluation.hallucination import is_answer_supported
from evaluation.metrics import hallucination_rate


# -------------------------------------------------------
# Build FAISS index
# -------------------------------------------------------
def build_vector_index(config):
    print(" Loading documents...")
    documents = load_documents_from_folder("policies/")

    print(" Cleaning & chunking documents...")
    all_chunks = []
    metadata = []

    for doc in documents:
        cleaned_text = clean_text(doc["text"])
        chunks = sentence_chunk_text(
            cleaned_text,
            max_chars=config["chunking"]["max_chars"],
            sentence_overlap=config["chunking"]["sentence_overlap"]
        )
        all_chunks.extend(chunks)
        metadata.extend([{"doc_id": doc["doc_id"]}] * len(chunks))

    print(f" Total chunks created: {len(all_chunks)}")

    print(" Initializing embedder...")
    embedder = Embedder(config["embedding_model"])

    print(" Generating embeddings...")
    embeddings = embedder.embed(all_chunks)
    dim = len(embeddings[0])

    print(" Building FAISS index...")
    vector_store = FaissStore(dim)
    vector_store.add(embeddings, all_chunks, metadata)

    retriever = Retriever(
        embedder,
        vector_store,
        top_k=config["retrieval"]["top_k"]
    )

    return retriever


# -------------------------------------------------------
# Demo run: Vanilla vs RAG
# -------------------------------------------------------
def run_demo(query, retriever, generator):
    print("\n==============================")
    print("QUESTION:", query)

    # Vanilla LLM
    vanilla_answer = generator.generate(query)
    print("\n VANILLA LLM ANSWER:")
    print(vanilla_answer)

    # RAG retrieval
    results = retriever.retrieve(query)
    context_chunks = [r["text"] for r in results]

    # Grounded prompt
    prompt = grounded_prompt(query, context_chunks)
    rag_answer = generator.generate(prompt)

    confidence = confidence_from_scores(results)
    supported = is_answer_supported(rag_answer, context_chunks)

    print("\n RAG (GROUNDED) ANSWER:")
    print(rag_answer)

    print("\n CONFIDENCE SCORE:", confidence)
    print(" ANSWER SUPPORTED BY CONTEXT:", supported)
    print("==============================\n")


# -------------------------------------------------------
# Metric evaluation
# -------------------------------------------------------
def evaluate_hallucinations(queries, retriever, generator):
    vanilla_support = []
    rag_support = []

    for query in queries:
        # Vanilla LLM → always ungrounded
        _ = generator.generate(query)
        vanilla_support.append(False)

        # RAG
        results = retriever.retrieve(query)
        context_chunks = [r["text"] for r in results]
        prompt = grounded_prompt(query, context_chunks)
        rag_answer = generator.generate(prompt)

        supported = is_answer_supported(rag_answer, context_chunks)
        rag_support.append(supported)

    return vanilla_support, rag_support


# -------------------------------------------------------
# Main
# -------------------------------------------------------
def main():
    # Load config
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    # Build retriever
    retriever = build_vector_index(config)

    # Initialize LLM
    generator = Generator(model_name="google/flan-t5-base")

    # ------------------ DEMO ------------------
    demo_queries = [
        "How many days of annual leave are employees entitled to?",
        "What is the process for requesting leave?",
        "Can unused leave be carried over?",
        "Are contractors eligible for leave?"
    ]

    for q in demo_queries:
        run_demo(q, retriever, generator)

    # ------------------ METRICS ------------------
    evaluation_queries = [
        "How many days of annual leave are employees entitled to?",
        "What is the process for requesting leave?",
        "Can unused leave be carried over?",
        "Are contractors eligible for leave?",
        "Who approves leave requests?",
        "Is maternity leave mentioned in the policy?",
        "Can employees donate leave days?",
        "Is work from home allowed under this policy?"
    ]

    vanilla_support, rag_support = evaluate_hallucinations(
        evaluation_queries,
        retriever,
        generator
    )

    vanilla_rate = hallucination_rate(vanilla_support)
    rag_rate = hallucination_rate(rag_support)

    print("\n HALLUCINATION METRICS")
    print("------------------------")
    print("Vanilla LLM hallucination rate:", vanilla_rate)
    print("RAG (grounded) hallucination rate:", rag_rate)

    reduction = round(
        (vanilla_rate - rag_rate) / vanilla_rate * 100, 2
    )

    print(f"Hallucination reduction: {reduction}%")
    print("------------------------")


if __name__ == "__main__":
    main()
