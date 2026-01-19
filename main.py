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


def build_vector_index(config):
    """
    Loads PDFs, cleans text, chunks, embeds, and builds FAISS index.
    """
    print("Loading documents...")
    documents = load_documents_from_folder("policies/")

    print("Cleaning & chunking documents...")
    all_chunks = []
    metadata = []

    for doc in documents:
        cleaned = clean_text(doc["text"])
        chunks = sentence_chunk_text(
            cleaned,
            max_chars=config["chunking"]["max_chars"],
            sentence_overlap=config["chunking"]["sentence_overlap"]
        )
        all_chunks.extend(chunks)
        metadata.extend([{"doc_id": doc["doc_id"]}] * len(chunks))

    print(f"Total chunks created: {len(all_chunks)}")

    print("Initializing embedder...")
    embedder = Embedder(config["embedding_model"])

    print("Generating embeddings...")
    embeddings = embedder.embed(all_chunks)
    dim = len(embeddings[0])

    print("Building FAISS index...")
    vector_store = FaissStore(dim)
    vector_store.add(embeddings, all_chunks, metadata)

    retriever = Retriever(
        embedder,
        vector_store,
        top_k=config["retrieval"]["top_k"]
    )

    return retriever


def run_query(query, retriever, generator):
    """
    Runs both Vanilla LLM and RAG (grounded) for comparison.
    """
    print("\n==============================")
    print("QUESTION:", query)

    # Vanilla LLM
    vanilla_answer = generator.generate(query)
    print("\n VANILLA LLM ANSWER:")
    print(vanilla_answer)

    # RAG retrieval
    results = retriever.retrieve(query)
    context_chunks = [r["text"] for r in results]

    # Grounded RAG prompt
    prompt = grounded_prompt(query, context_chunks)
    rag_answer = generator.generate(prompt)

    confidence = confidence_from_scores(results)
    supported = is_answer_supported(rag_answer, context_chunks)

    print("\n RAG (GROUNDED) ANSWER:")
    print(rag_answer)

    print("\n CONFIDENCE SCORE:", confidence)
    print(" ANSWER SUPPORTED BY CONTEXT:", supported)

    print("==============================\n")


def main():
    # Load configuration
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    # Build retrieval system
    retriever = build_vector_index(config)

    # Initialize generator
    generator = Generator(model_name="google/flan-t5-base")

    # Test queries
    test_queries = [
        "How many days of annual leave are employees entitled to?",
        "What is the process for requesting leave?",
        "Can unused leave be carried over?",
        "Are contractors eligible for leave?"
    ]

    for query in test_queries:
        run_query(query, retriever, generator)


if __name__ == "__main__":
    main()
