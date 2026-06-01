"""
Extract readable text from uploaded files for inclusion in model context.
Supports: text, code, CSV, JSON, PDF, images (sent as description).
"""

import os
import mimetypes

# Recognized text extensions
TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp",
    ".h", ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".scala",
    ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat", ".cmd",
    ".html", ".htm", ".css", ".scss", ".less", ".xml", ".svg",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".env",
    ".csv", ".tsv", ".sql", ".r", ".R", ".m", ".jl",
    ".tex", ".bib", ".log", ".dockerfile", ".makefile",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}


def classify_file(filepath: str) -> str:
    """Return 'text', 'pdf', 'image', or 'unknown'."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext in TEXT_EXTENSIONS:
        return "text"
    if ext == ".pdf":
        return "pdf"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    # Try mime
    mime, _ = mimetypes.guess_type(filepath)
    if mime and mime.startswith("text/"):
        return "text"
    return "unknown"


def extract_text(filepath: str) -> tuple[str, str]:
    """
    Extract text content from a file.
    Returns (filetype, extracted_text).
    """
    ftype = classify_file(filepath)
    filename = os.path.basename(filepath)

    if ftype == "text":
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(500_000)  # cap at ~500K chars
            return "text", content
        except Exception as e:
            return "text", f"[Error reading file: {e}]"

    elif ftype == "pdf":
        try:
            import PyPDF2
            text_parts = []
            with open(filepath, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for i, page in enumerate(reader.pages[:100]):  # cap pages
                    text_parts.append(f"--- Page {i+1} ---\n{page.extract_text() or '[no text]'}")
            return "pdf", "\n\n".join(text_parts)
        except ImportError:
            return "pdf", "[PDF support requires PyPDF2 — install it with: pip install PyPDF2]"
        except Exception as e:
            return "pdf", f"[Error reading PDF: {e}]"

    elif ftype == "image":
        return "image", f"[Image file: {filename} — the model will analyze this if it supports vision]"

    else:
        return "unknown", f"[Unsupported file type: {filename}]"
