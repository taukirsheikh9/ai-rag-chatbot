"""Tests for citation marker validation."""

import pytest

from app.rag.citations import resolve_citations


@pytest.mark.parametrize(
    ("text", "source_count", "expected_text", "expected_cited"),
    [
        ("Two years [1]. Six months [2].", 3, "Two years [1]. Six months [2].", [1, 2]),
        ("Covered [1, 2].", 2, "Covered [1, 2].", [1, 2]),
        ("Covered [2][1]. Again [2].", 2, "Covered [2][1]. Again [2].", [1, 2]),
        ("Covered [1][3].", 2, "Covered [1].", [1]),
        ("Covered [1, 5].", 2, "Covered [1].", [1]),
        ("Invented [5]. Real [1].", 2, "Invented. Real [1].", [1]),
        ("Zero is not a source [0].", 2, "Zero is not a source.", []),
        ("Founded in [2023].", 2, "Founded in [2023].", []),
        ("No citations here.", 2, "No citations here.", []),
    ],
)
def test_resolve_citations(
    text: str, source_count: int, expected_text: str, expected_cited: list[int]
) -> None:
    assert resolve_citations(text, source_count) == (expected_text, expected_cited)
