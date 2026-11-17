# tests/test_pytest_parser_matching.py

from parsers.pytest_parser import PytestLogParser, FailureBlock


def test_exact_match_avoids_substring_collision():
    parser = PytestLogParser()

    blocks = [
        FailureBlock(
            kind="FAILED",
            title="test_login",
            content="E   AssertionError: A",
        ),
        FailureBlock(
            kind="FAILED",
            title="test_login_invalid",
            content="E   AssertionError: B",
        ),
    ]

    used = set()

    result = parser._match_block(
        kind="FAILED",
        nodeid="tests/test_auth.py::test_login_invalid",
        blocks=blocks,
        used_blocks=used,
    )

    assert result is not None
    assert result.title == "test_login_invalid"
    assert used == {1}


def test_ambiguous_match_returns_none():
    parser = PytestLogParser()

    blocks = [
        FailureBlock("FAILED", "test_login", "error A"),
        FailureBlock("FAILED", "test_login", "error B"),
    ]

    used = set()

    result = parser._match_block(
        kind="FAILED",
        nodeid="tests/test_auth.py::test_login",
        blocks=blocks,
        used_blocks=used,
    )

    assert result is None
    assert used == set()


def test_no_unrelated_fallback():
    parser = PytestLogParser()

    blocks = [
        FailureBlock(
            "FAILED",
            "test_register",
            "E   ValueError: unrelated",
        ),
    ]

    result = parser._match_block(
        kind="FAILED",
        nodeid="tests/test_auth.py::test_login",
        blocks=blocks,
        used_blocks=set(),
    )

    assert result is None