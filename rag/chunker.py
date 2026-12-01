"""Splits documents into overlapping chunks.

Markdown headings are used to split a document into sections first, then each
section is cut into windows of roughly `chunk_size` words with `overlap` words
shared between neighbouring chunks. Sentences are kept whole.
"""
import re

from .text_utils import split_sentences


def _sections(text):
    current_heading = ""
    buffer = []
    for line in text.splitlines():
        if re.match(r"^#{1,6}\s", line):
            if buffer:
                yield current_heading, " ".join(buffer)
                buffer = []
            current_heading = line.lstrip("# ").strip()
        elif line.strip():
            buffer.append(line.strip())
    if buffer:
        yield current_heading, " ".join(buffer)


def chunk_document(doc, chunk_size=120, overlap=30):
    chunks = []
    for heading, section_text in _sections(doc["text"]):
        sentences = split_sentences(section_text)
        window = []
        word_count = 0
        for sent in sentences:
            n = len(sent.split())
            if window and word_count + n > chunk_size:
                chunks.append((heading, " ".join(window)))
                # keep the last sentences as overlap for the next chunk
                kept, kept_words = [], 0
                for s in reversed(window):
                    if kept_words + len(s.split()) > overlap:
                        break
                    kept.insert(0, s)
                    kept_words += len(s.split())
                window, word_count = kept, kept_words
            window.append(sent)
            word_count += n
        if window:
            chunks.append((heading, " ".join(window)))

    result = []
    for i, (heading, text) in enumerate(chunks):
        result.append({
            "chunk_id": f"{doc['doc_id']}#{i}",
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "section": heading,
            "text": text,
        })
    return result


def chunk_documents(docs, chunk_size=120, overlap=30):
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size, overlap))
    return all_chunks
