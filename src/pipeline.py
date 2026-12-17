
import re
import logging
from pathlib import Path
import fitz
from docx import Document

logger = logging.getLogger("week6_pipeline")

def extract_text(path):
    path = Path(path)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return []

    suffix = path.suffix.lower()
    if path.stat().st_size == 0:
        logger.warning("Empty file skipped: %s", path.name)
        return []

    sections = []
    try:
        if suffix == ".pdf":
            with fitz.open(path) as pdf:
                if pdf.needs_pass:
                    logger.warning("Password-protected PDF skipped: %s", path.name)
                    return []
                for page_number, page in enumerate(pdf, start=1):
                    text = page.get_text("text").strip()
                    if text:
                        sections.append({"page": page_number, "text": text})
            if not sections:
                logger.warning("No embedded text found; scanned PDF skipped (OCR needed): %s", path.name)

        elif suffix == ".docx":
            doc = Document(path)
            paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            if paragraphs:
                # Treat a Word document as one section unless heading styles divide it.
                current_section = 1
                buffer = []
                for paragraph in doc.paragraphs:
                    text = paragraph.text.strip()
                    if not text:
                        continue
                    if paragraph.style and paragraph.style.name.lower().startswith("heading") and buffer:
                        sections.append({"page": current_section, "text": "\\n".join(buffer)})
                        current_section += 1
                        buffer = [text]
                    else:
                        buffer.append(text)
                if buffer:
                    sections.append({"page": current_section, "text": "\\n".join(buffer)})

        elif suffix == ".txt":
            raw_text = None
            for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
                try:
                    raw_text = path.read_text(encoding=encoding)
                    break
                except UnicodeDecodeError:
                    logger.warning("Encoding %s failed for %s; trying next encoding.", encoding, path.name)
            if raw_text is None:
                raw_text = path.read_text(encoding="utf-8", errors="replace")
                logger.warning("Replacement decoding used for %s.", path.name)
            for section_number, text in enumerate(raw_text.split("\\f"), start=1):
                if text.strip():
                    sections.append({"page": section_number, "text": text.strip()})
        else:
            logger.warning("Unsupported file type skipped: %s", path.name)
            return []

    except Exception as exc:
        logger.warning("Could not extract %s: %s: %s", path.name, type(exc).__name__, exc)
        return []

    return sections


def token_list(text):
    try:
        import tiktoken
        try:
            encoder = tiktoken.get_encoding("cl100k_base")
            return encoder.encode(text)
        except Exception:
            return re.findall(r"\w+|[^\w\s]", text)
    except Exception:
        return re.findall(r"\w+|[^\w\s]", text)


def token_text(tokens):
    try:
        import tiktoken
        if tokens and isinstance(tokens[0], int):
            return tiktoken.get_encoding("cl100k_base").decode(tokens)
    except Exception:
        pass
    return " ".join(str(token) for token in tokens)


def chunk_text(text, chunk_size=450, overlap=75):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    tokens = token_list(text)
    chunks = []
    step = chunk_size - overlap
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        piece = token_text(tokens[start:end]).strip()
        if piece:
            chunks.append({"text": piece, "start_token": start, "end_token": end})
        if end == len(tokens):
            break
        start += step
    return chunks


def stable_chunk_id(document_id, page, chunk_index, text):
    key = f"{document_id}|{page}|{chunk_index}|{text.strip()}"
    return __import__("hashlib").sha256(key.encode("utf-8")).hexdigest()
