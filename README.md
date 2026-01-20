# Enterprise Policy Question Answering System (RAG)

This project implements a **production-style Retrieval-Augmented Generation (RAG) system** for answering questions over enterprise policy documents (PDFs).  
The system focuses on **reducing LLM hallucinations** through **semantic retrieval, grounded prompting, and quantitative evaluation**.

Unlike simple chatbot demos, this project emphasizes **retrieval quality, system modularity, and hallucination metrics**.

---

## 🚀 Key Features

- 📄 **PDF ingestion** for real-world enterprise policy documents  
- ✂️ **Sentence-aware chunking** to preserve semantic coherence  
- 🔎 **FAISS-based vector search** for efficient semantic retrieval  
- 🧠 **Sentence Transformer embeddings** for document representation  
- 🧾 **Grounded prompt design** to prevent unsupported answers  
- 📉 **Hallucination rate evaluation** comparing vanilla LLM vs RAG  
- 📊 **Confidence scoring** based on retrieval similarity  
- 🧱 **Modular, production-oriented architecture**

---

## 🏗️ System Architecture
```markdown
PDF Policies
↓
Text Extraction & Cleaning
↓
Sentence-aware Chunking
↓
Embeddings (Sentence Transformers)
↓
FAISS Vector Index
↓
Retriever (Top-k Semantic Search)
↓
Grounded Prompt Construction
↓
LLM Generation
↓
Answer + Confidence + Hallucination Check
```

---

## 📁 Project Structure
```markdown
rag_system/
├── policies/ # Raw PDF policy documents (ignored in git)
├── ingestion/ # PDF loading & text cleaning
├── chunking/ # Sentence-aware chunking logic
├── embeddings/ # Embedding model wrapper
├── vector_store/ # FAISS vector index
├── retrieval/ # Semantic retriever
├── prompting/ # Grounded prompt templates
├── generation/ # LLM generation module
├── evaluation/ # Confidence & hallucination metrics
├── config.yaml # Central configuration
├── main.py # End-to-end pipeline + evaluation
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```
### 2. Create a virtual environment (recommended)
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```
### 3. Install dependencies
```bash
pip install -r requirements.txt
```
### 4. Download NLTK tokenizer
```bash
import nltk
nltk.download("punkt")
```

---

## 📄 Adding Documents

Place your policy PDFs inside the policies/ folder:
```markdown
policies/
├── leave_policy.pdf
├── hr_policy.pdf
└── employee_handbook.pdf
```
⚠️ The policies/ folder is intentionally ignored in Git to avoid committing sensitive or proprietary documents.

---

## ▶️ Running the System

Run the full RAG pipeline and evaluation:
```bash
python main.py
```

This will:
- Build the FAISS index
- Run demo queries (vanilla LLM vs grounded RAG)
- Compute hallucination metrics
- Print hallucination reduction percentage

---

## 📊 Evaluation Methodology
Hallucination Definition

An answer is considered a hallucination if the context of the retrieved document does not support it.

Metrics
- Hallucination Rate
hallucination_rate = unsupported_answers / total_queries

Results (Typical)
- Vanilla LLM hallucination rate: ~100%
- Grounded RAG hallucination rate: ~60–65%
- Hallucination reduction: ~35–40%
Exact numbers vary based on documents and queries.

---

## 🧠 Key Insights

- Retrieval quality and prompt constraints matter more than model choice
- Grounded prompts with explicit refusal rules significantly reduce hallucinations
- Many LLM failures originate from missing or ambiguous retrieval context
- Quantitative evaluation is essential for trustworthy RAG systems

---

## 🛠️ Technologies Used

- Python
- FAISS (Vector Search)
- Sentence Transformers
- HuggingFace Transformers (FLAN-T5)
- PyPDF
- NLTK
- PyYAML

---

## 📌 Future Improvements

- Persist FAISS index across runs
- Add cross-encoder reranking
- Improve hallucination detection using NLI models
- Add FastAPI or Streamlit interface
- Support multi-document citations

---

## 📬 Contact
If you have questions or feedback, feel free to reach out via LinkedIn.

---
