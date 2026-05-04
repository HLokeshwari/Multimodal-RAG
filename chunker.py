import os
import hashlib
from typing import List, Dict, Any, Tuple

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _load_documents(file_path: str):
    """Load documents using the appropriate LangChain loader based on file extension."""
    ext = file_path.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        loader = PyPDFLoader(file_path)
    elif ext == "docx":
        loader = Docx2txtLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding="utf-8")
    return loader.load()


def paragraph_chunks_with_meta(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Returns (chunks, meta_list) where meta_list[i] corresponds to chunks[i].
    Uses LangChain RecursiveCharacterTextSplitter for production-grade chunking.
    """
    docs = _load_documents(file_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    split_docs = splitter.split_documents(docs)

    file_stat = os.stat(file_path)
    file_type = file_path.lower().rsplit(".", 1)[-1]
    fhash = _file_hash(file_path)
    file_size = file_stat.st_size
    total = len(split_docs)

    chunks: List[str] = []
    meta_list: List[Dict[str, Any]] = []

    for i, doc in enumerate(split_docs):
        text = doc.page_content.strip()
        if not text:
            continue

        if i == 0:
            position = "first"
        elif i == total - 1:
            position = "last"
        else:
            position = "middle"

        meta_list.append({
            "source":          os.path.basename(file_path),
            "file_type":       file_type,
            "file_size_bytes": file_size,
            "file_hash":       fhash,
            "page_number":     doc.metadata.get("page"),
            "section_heading": doc.metadata.get("source", ""),
            "chunk_index":     i,
            "total_chunks":    total,
            "chunk_position":  position,
            "word_count":      len(text.split()),
            "char_len":        len(text),
        })
        chunks.append(text)

    # fix total_chunks after filtering empty chunks
    actual_total = len(chunks)
    for m in meta_list:
        m["total_chunks"] = actual_total

    return chunks, meta_list


# kept for backward compat
def extract_text(file_path: str) -> str:
    paras = extract_with_meta(file_path)
    return "\n\n".join(p["text"] for p in paras)


def paragraph_chunks(text: str, min_chars: int = 200, max_chars: int = 1500) -> List[str]:
    text = text.replace("\r\n", "\n")
    raw = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    merged: List[str] = []
    buf = ""
    for p in raw:
        if len(buf) + len(p) + 1 < min_chars:
            buf = (buf + "\n\n" + p).strip() if buf else p
            continue
        if buf:
            merged.append(buf)
            buf = ""
        if len(p) <= max_chars:
            merged.append(p)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", p)
            cur = ""
            for s in sentences:
                if len(cur) + len(s) + 1 > max_chars and cur:
                    merged.append(cur.strip())
                    cur = s
                else:
                    cur = (cur + " " + s).strip()
            if cur:
                merged.append(cur.strip())
    if buf:
        merged.append(buf)
    return merged
