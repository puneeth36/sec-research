"""Tests for splitting an answer into claims and attaching citations.

Run with: python test_claim_units.py (no API keys or database needed).
"""

from groundedness_eval import extract_claim_units

TABLE = (
    "| Function | 2024 | 2026 |\n"
    "|---|---|---|\n"
    "| Operations | 86,000 | 89,000 |\n"
    "| Sales | 45,000 | 43,000 |"
)


def citations_by_text(answer):
    return {unit["text"]: unit["citations"] for unit in extract_claim_units(answer)}


def test_source_note_after_table_applies_to_rows():
    units = citations_by_text(TABLE + "\n\nSources: [MSFT 2024-07-30 #6; 2026-07-29 #7]")
    expected = ["[MSFT 2024-07-30 #6]", "[MSFT 2026-07-29 #7]"]
    assert units["Operations | 86,000 | 89,000"] == expected
    assert units["Sales | 45,000 | 43,000"] == expected


def test_figures_are_from_note_applies_to_rows():
    answer = TABLE + (
        "\n\nThe 2024 figures are from [MSFT 2024-07-30 #6] and the 2026 figures "
        "are from [MSFT 2026-07-29 #7]."
    )
    assert citations_by_text(answer)["Operations | 86,000 | 89,000"] == [
        "[MSFT 2024-07-30 #6]",
        "[MSFT 2026-07-29 #7]",
    ]


def test_ordinary_paragraph_after_table_does_not_apply():
    # A cited claim after a table is about itself, not a note on the table.
    answer = TABLE + "\n\nHeadcount fell in fiscal 2026 [MSFT 2026-07-29 #7]."
    assert citations_by_text(answer)["Operations | 86,000 | 89,000"] == []


def test_source_note_must_follow_directly():
    answer = TABLE + "\n\nSome text in between.\n\nSources: [MSFT 2026-07-29 #7]"
    assert citations_by_text(answer)["Operations | 86,000 | 89,000"] == []


def test_row_citations_are_kept():
    # Rows that cite for themselves keep their own citations.
    answer = (
        "| Year | Total |\n|---|---|\n"
        "| 2024 | $53.0B [AAPL 2024-11-01 #24] |\n"
        "| 2026 | $89.7B [AAPL 2026-11-03 #29] |\n\n"
        "Sources: [AAPL 2025-10-31 #25]"
    )
    units = citations_by_text(answer)
    assert units["2024 | $53.0B"] == ["[AAPL 2024-11-01 #24]"]
    assert units["2026 | $89.7B"] == ["[AAPL 2026-11-03 #29]"]


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} claim-unit tests passed")
