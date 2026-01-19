import os
from ingestion.pdf_loader import load_pdf_text

def load_documents_from_folder(folder_path):
    documents = []

    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            path = os.path.join(folder_path, file)
            text = load_pdf_text(path)

            documents.append({
                "doc_id": file.replace(".pdf", ""),
                "text": text
            })

    return documents
