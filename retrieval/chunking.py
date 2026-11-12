import uuid

from api.models.schemas import Chunk

def chunk_text(
    text: str,
    chunk_size: int = 800, #800的characters刚好是一段话，包含比较完整的语义单元
    overlap: int = 150,
) -> list[str]:

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # 如果不是文本末尾，尽量寻找自然边界
        if end < len(text):
            boundary_candidates = [
                text.rfind("\n\n", start, end),
                text.rfind("\n", start, end),
                text.rfind(". ", start, end),
                text.rfind("; ", start, end),
                text.rfind(" ", start, end),
            ]

            boundary = max(boundary_candidates)

            # 防止找到离 start 太近的边界，
            # 导致产生特别小的 chunk
            min_boundary = start + int(chunk_size * 0.6)

            if boundary >= min_boundary:
                if text[boundary:boundary + 2] in ("\n\n", ". ", "; "):
                    end = boundary + 1
                else:
                    end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        # overlap，给相邻 chunk 保留上下文
        next_start = max(0, end - overlap)

        # 尽量不要从单词中间开始
        space = text.find(" ", next_start, end)

        if space != -1:
            next_start = space + 1

        # 防御性检查，避免死循环
        if next_start <= start:
            next_start = end

        start = next_start

    return chunks

def pages_to_chunks(document_id: str, filename: str, pages: list[tuple[int, str]]) -> list[Chunk]:
    chunks = []
    for page_number, text in pages:
        page_chunks = chunk_text(text)
        for chunk_text_value in page_chunks:
            chunks.append(
                Chunk(
                    chunk_id = str(uuid.uuid4()),
                    document_id = document_id,
                    text = chunk_text_value,
                    page = page_number,
                    filename = filename,
                )
            )

    return chunks

