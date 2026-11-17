
# tests/test_pytest_parser.py

from parsers.pytest_parser import PytestLogParser


def test_single_assertion_failure():

    content = """
================ FAILURES ================
____________ test_login ______________

tests/test_auth.py:42: in test_login
    assert response.status_code == 401

E   AssertionError: assert 500 == 401

src/auth/service.py:85: in login
    return validate_token(token)

========= short test summary info =========
FAILED tests/test_auth.py::test_login - AssertionError
1 failed
"""

    parser = PytestLogParser()

    signals = parser.parse(
        job_id=123,
        content=content,
    )

    assert len(signals) == 1

    signal = signals[0]

    assert signal.test_nodeid == (
        "tests/test_auth.py::test_login"
    )

    assert signal.exception_type == "AssertionError"

    assert signal.message == "assert 500 == 401"

    assert signal.category == "test_failure"

    assert any(
        frame.file == "src/auth/service.py"
        and frame.line == 85
        for frame in signal.stack_frames
    )


def test_multiple_failures():

    content = """
================ FAILURES ================

____________ test_login ______________
tests/test_auth.py:42: in test_login
E   AssertionError: wrong status

____________ test_register ______________
tests/test_user.py:30: in test_register
E   ValueError: invalid input

========= short test summary info =========
FAILED tests/test_auth.py::test_login - AssertionError
FAILED tests/test_user.py::test_register - ValueError
2 failed
"""

    parser = PytestLogParser()

    signals = parser.parse(
        job_id=456,
        content=content,
    )

    assert len(signals) == 2

    assert signals[0].test_nodeid == (
        "tests/test_auth.py::test_login"
    )

    assert signals[1].test_nodeid == (
        "tests/test_user.py::test_register"
    )

    assert signals[0].exception_type == (
        "AssertionError"
    )

    assert signals[1].exception_type == "ValueError"

    assert signals[0].signal_id != (
        signals[1].signal_id
    )


def test_ansi_and_timestamp():

    content = (
        "2026-11-16T08:00:00.000Z "
        "\x1b[31mFAILED tests/test_a.py::test_x\x1b[0m\n"
    )

    parser = PytestLogParser()

    normalized = parser.normalize(content)

    assert "\x1b" not in normalized
    assert "2026-11-16" not in normalized
    assert "FAILED tests/test_a.py::test_x" in normalized


def test_stable_signal_id():

    content = """
========= short test summary info =========
FAILED tests/test_a.py::test_x - AssertionError
"""

    parser = PytestLogParser()

    first = parser.parse(123, content)
    second = parser.parse(123, content)

    assert first[0].signal_id == (
        second[0].signal_id
    )
