from nltk.tokenize import sent_tokenize

def sentence_chunk_text(text, max_chars=1000, sentence_overlap=1):
    sentences = sent_tokenize(text)

    chunks = []
    current_chunk = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent)

        if current_len + sent_len <= max_chars:
            current_chunk.append(sent)
            current_len += sent_len
        else:
            chunks.append(" ".join(current_chunk))

            current_chunk = current_chunk[-sentence_overlap:] if sentence_overlap else []
            current_len = sum(len(s) for s in current_chunk)

            current_chunk.append(sent)
            current_len += sent_len

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks
