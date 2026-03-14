import re
from pypdf import PdfReader
from docx import Document
import os

def clean_text(text):
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def load_pdf_file(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text() + "\n"
    return clean_text(text)

def load_docx_file(path):
    doc = Document(path)
    text = "\n".join([p.text.strip() for p in doc.paragraphs if p.text.strip()])
    return clean_text(text)

def load_txt_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        return clean_text(f.read())

def load_file(path):
    filename = os.path.basename(path)
    if filename.startswith("~$") or filename.startswith("."):
        return None
    if path.endswith(".pdf"):
        return load_pdf_file(path)
    elif path.endswith(".docx"):
        return load_docx_file(path)
    elif path.endswith(".txt"):
        return load_txt_file(path)
    else:
        print(f"⚠ Unsupported file type: {path}")
        return None

def chunk_text(text, chunk_size=800, overlap=150):
    sentences = text.split(". ")
    chunks = []
    current_chunk = ""
    for sent in sentences:
        if len(current_chunk) + len(sent) < chunk_size:
            current_chunk += sent + ". "
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sent + ". "
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks