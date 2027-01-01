"""Tests for document chunking."""

from app.ingestion.chunker import DocumentChunk, chunk_document, make_chunk_id
from app.ingestion.pdf_extractor import ExtractedDocument, PageText


def _document(*page_texts: str, document_id: str = "doc123") -> ExtractedDocument:
    return ExtractedDocument(
        document_id=document_id,
        filename="manual.pdf",
        page_count=len(page_texts),
        pages=tuple(
            PageText(page_number=number, text=text)
            for number, text in enumerate(page_texts, start=1)
        ),
        empty_pages=(),
    )


def _numbered_words(start: int, count: int) -> str:
    """Unique, fixed-width words make overlap and coverage easy to verify."""
    return " ".join(f"w{n:05d}" for n in range(start, start + count))


def test_short_page_becomes_single_chunk_with_full_metadata() -> None:
    document = _document("A short page about retrieval.")

    chunks = chunk_document(document, chunk_size=200, chunk_overlap=20)

    assert chunks == [
        DocumentChunk(
            chunk_id="doc123-p1-c0",
            document_id="doc123",
            filename="manual.pdf",
            page_number=1,
            chunk_index=0,
            text="A short page about retrieval.",
        )
    ]


def test_long_page_is_split_into_chunks_within_size_limit() -> None:
    document = _document(_numbered_words(0, 300))

    chunks = chunk_document(document, chunk_size=200, chunk_overlap=40)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 200 for chunk in chunks)


def test_chunks_do_not_split_words_and_cover_all_content() -> None:
    source_words = _numbered_words(0, 300).split()
    document = _document(" ".join(source_words))

    chunks = chunk_document(document, chunk_size=200, chunk_overlap=40)

    chunk_words = [word for chunk in chunks for word in chunk.text.split()]
    assert set(chunk_words) <= set(source_words)  # no partial words
    assert set(chunk_words) == set(source_words)  # nothing dropped


def test_consecutive_chunks_overlap() -> None:
    document = _document(_numbered_words(0, 300))

    chunks = chunk_document(document, chunk_size=200, chunk_overlap=40)

    for previous, current in zip(chunks, chunks[1:]):
        first_word_of_current = current.text.split()[0]
        assert first_word_of_current in previous.text.split()


def test_zero_overlap_produces_disjoint_chunks() -> None:
    document = _document(_numbered_words(0, 300))

    chunks = chunk_document(document, chunk_size=200, chunk_overlap=0)

    all_words = [word for chunk in chunks for word in chunk.text.split()]
    assert len(all_words) == len(set(all_words)) == 300


def test_prefers_paragraph_boundaries() -> None:
    first = "First paragraph sentence one. First paragraph sentence two."
    second = "Second paragraph sentence one. Second paragraph sentence two."
    document = _document(f"{first}\n\n{second}")

    chunks = chunk_document(document, chunk_size=80, chunk_overlap=0)

    assert [chunk.text for chunk in chunks] == [first, second]


def test_chunks_never_span_pages_and_keep_correct_page_numbers() -> None:
    page_texts = (
        _numbered_words(0, 80),
        _numbered_words(1000, 80),
        _numbered_words(2000, 80),
    )
    document = _document(*page_texts)

    chunks = chunk_document(document, chunk_size=150, chunk_overlap=30)

    assert {chunk.page_number for chunk in chunks} == {1, 2, 3}
    for chunk in chunks:
        assert chunk.text in page_texts[chunk.page_number - 1]


def test_chunk_ids_are_unique_sequential_and_deterministic() -> None:
    document = _document(_numbered_words(0, 100), _numbered_words(500, 100))

    first_run = chunk_document(document, chunk_size=150, chunk_overlap=30)
    second_run = chunk_document(document, chunk_size=150, chunk_overlap=30)

    assert [c.chunk_index for c in first_run] == list(range(len(first_run)))
    assert len({c.chunk_id for c in first_run}) == len(first_run)
    assert [c.chunk_id for c in first_run] == [c.chunk_id for c in second_run]
    for chunk in first_run:
        assert chunk.chunk_id == make_chunk_id(
            "doc123", chunk.page_number, chunk.chunk_index
        )


def test_metadata_is_flat_and_complete() -> None:
    chunk = chunk_document(_document("Some text."), chunk_size=100, chunk_overlap=10)[0]

    assert chunk.metadata == {
        "chunk_id": "doc123-p1-c0",
        "document_id": "doc123",
        "filename": "manual.pdf",
        "page_number": 1,
        "chunk_index": 0,
    }
    assert all(isinstance(value, (str, int)) for value in chunk.metadata.values())
