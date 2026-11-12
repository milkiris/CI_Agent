# ingestion/pdf_parser.py
import fitz

def parse_pdf(file_path: str) -> list[tuple[int, str]]:
    doc = fitz.open(file_path)

    pages = []

    for page_index, page in enumerate(doc):
        text = page.get_text("text")

        if text.strip():
            pages.append((page_index + 1, text))

    doc.close()

    return pages