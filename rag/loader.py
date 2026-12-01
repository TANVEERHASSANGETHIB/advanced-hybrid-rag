"""Loads documents from a folder. Supports .md, .txt and .pdf (pdf needs pypdf)."""
import os
import re


def _read_pdf(path):
    try:
        from pypdf import PdfReader
    except ImportError:
        print(f"  skipping {path} (install pypdf to read PDF files)")
        return ""
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def clean_text(text):
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents(folder):
    docs = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        ext = os.path.splitext(name)[1].lower()
        if ext in (".md", ".txt"):
            with open(path, encoding="utf-8") as f:
                text = f.read()
        elif ext == ".pdf":
            text = _read_pdf(path)
        else:
            continue
        text = clean_text(text)
        if not text:
            continue
        first_line = text.splitlines()[0]
        title = first_line.lstrip("# ").strip() if first_line.startswith("#") else os.path.splitext(name)[0]
        docs.append({"doc_id": name, "title": title, "text": text})
    return docs
