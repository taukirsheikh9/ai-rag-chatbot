"""Parsing and validation of ``[n]`` citation markers in model answers."""

import re

# Matches "[1]" and "[1, 2]" along with any horizontal whitespace before it.
# At most two digits (RETRIEVAL_TOP_K <= 50), so text like "[2023]" is left alone.
_MARKER = re.compile(r"(?P<space>[ \t]*)\[(?P<numbers>\d{1,2}(?:\s*,\s*\d{1,2})*)\]")


def resolve_citations(text: str, source_count: int) -> tuple[str, list[int]]:
    """Validate the citation markers in ``text`` against the available sources.

    Markers pointing to sources that do not exist (the model hallucinated a
    number) are removed so the answer never references a missing source.

    Args:
        text: Model answer containing ``[n]`` markers.
        source_count: Number of sources given to the model (valid ids are 1..n).

    Returns:
        The cleaned text and the sorted, unique source numbers it cites.
    """
    cited: set[int] = set()

    def _replace(match: re.Match[str]) -> str:
        numbers = [int(n) for n in re.split(r"\s*,\s*", match["numbers"])]
        valid = [n for n in numbers if 1 <= n <= source_count]
        if not valid:
            return ""
        cited.update(valid)
        if len(valid) == len(numbers):
            return match.group(0)
        return f"{match['space']}[{', '.join(map(str, valid))}]"

    cleaned = _MARKER.sub(_replace, text)
    return cleaned, sorted(cited)
