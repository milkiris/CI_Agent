
# tests/test_diff_matcher.py

from models.github import CommitDiff, ChangedFile
from models.failure import FailureSignal, StackFrame
from matching.diff_matcher import DiffMatcher


def make_signal(
    path: str,
    line: int,
    signal_id: str = "sig_test",
) -> FailureSignal:

    return FailureSignal(
        signal_id=signal_id,
        source_job_id=123,
        category="test_failure",
        test_nodeid="tests/test_auth.py::test_login",
        exception_type="AssertionError",
        message="wrong status",
        stack_frames=[
            StackFrame(
                file=path,
                line=line,
            )
        ],
        raw_excerpt="E AssertionError: wrong status",
    )


def make_diff() -> CommitDiff:

    return CommitDiff(
        base_sha="aaa111",
        head_sha="bbb222",
        files=[
            ChangedFile(
                filename="src/auth/service.py",
                status="modified",
                additions=1,
                deletions=1,
                patch=(
                    "@@ -83,4 +83,4 @@\n"
                    " context_a\n"
                    "-old_line\n"
                    "+new_line\n"
                    " context_b\n"
                    " context_c\n"
                ),
            )
        ],
        additions=1,
        deletions=1,
    )


def test_extract_added_lines():

    matcher = DiffMatcher()

    patch = (
        "@@ -10,3 +10,4 @@\n"
        " context\n"
        "-old\n"
        "+new_a\n"
        "+new_b\n"
        " context\n"
    )

    lines = matcher.extract_added_lines(patch)

    assert lines == {11, 12}


def test_exact_line_match():

    matcher = DiffMatcher()

    signal = make_signal(
        "src/auth/service.py",
        84,
    )

    matches = matcher.match(
        [signal],
        make_diff(),
    )

    assert len(matches) == 1

    assert matches[0].match_type == "exact_line"

    assert matches[0].line_number == 84


def test_same_file_match():

    matcher = DiffMatcher()

    signal = make_signal(
        "src/auth/service.py",
        100,
    )

    matches = matcher.match(
        [signal],
        make_diff(),
    )

    assert len(matches) == 1

    assert matches[0].match_type == "same_file"


def test_no_match():

    matcher = DiffMatcher()

    signal = make_signal(
        "src/payment/service.py",
        84,
    )

    matches = matcher.match(
        [signal],
        make_diff(),
    )

    assert matches == []


def test_absolute_path():

    matcher = DiffMatcher()

    signal = make_signal(
        "/home/runner/work/repo/repo/"
        "src/auth/service.py",
        84,
    )

    matches = matcher.match(
        [signal],
        make_diff(),
    )

    assert len(matches) == 1
    assert matches[0].match_type == "exact_line"


def test_diff_none():

    matcher = DiffMatcher()

    signal = make_signal(
        "src/auth/service.py",
        84,
    )

    assert matcher.match([signal], None) == []


def test_missing_patch():

    matcher = DiffMatcher()
    

    diff = make_diff()
    diff.files[0].patch = None

    signal = make_signal(
        "src/auth/service.py",
        84,
    )

    matches = matcher.match([signal], diff)

    assert len(matches) == 1
    assert matches[0].match_type == "same_file"
    
def test_two_changed_files():
    matcher = DiffMatcher()
    diff = make_diff()

    # 1. 添加第二个 ChangedFile
    diff.files.append(
        ChangedFile(
            filename="src/auth/token.py",
            status="modified",
            additions=1,
            deletions=1,
            patch=(
                "@@ -40,3 +40,3 @@\n"
                " context\n"
                "-old_token\n"
                "+new_token\n"
                " context\n"
            ),
        )
    )

    # 2. 创建一个 FailureSignal
    signal = make_signal(
        "src/auth/service.py",
        84,
    )

    # 3. 为同一个 Signal 添加第二个 StackFrame
    signal.stack_frames.append(
        StackFrame(
            file="src/auth/token.py",
            line=41,
        )
    )

    # 4. 匹配
    matches = matcher.match([signal], diff)

    # 5. 验证两个文件都被匹配
    assert len(matches) == 2

    assert {m.file_path for m in matches} == {
        "src/auth/service.py",
        "src/auth/token.py",
    }

    assert all(
        m.match_type == "exact_line"
        for m in matches
    )

    assert all(
        m.signal_id == signal.signal_id
        for m in matches
    )


def test_multiple_diff_hunks():
    matcher = DiffMatcher()

    patch = (
        "@@ -10,3 +10,3 @@\n"
        " context_a\n"
        "-old_a\n"
        "+new_a\n"
        " context_b\n"
        "@@ -100,3 +100,4 @@\n"
        " context_c\n"
        "-old_b\n"
        "+new_b\n"
        "+new_c\n"
        " context_d\n"
    )

    added_lines = matcher.extract_added_lines(patch)

    assert added_lines == {11, 101, 102}
    

def test_exact_match_in_second_hunk():
    matcher = DiffMatcher()
    diff = make_diff()

    diff.files[0].patch = (
        "@@ -10,3 +10,3 @@\n"
        " context_a\n"
        "-old_a\n"
        "+new_a\n"
        " context_b\n"
        "@@ -100,3 +100,4 @@\n"
        " context_c\n"
        "-old_b\n"
        "+new_b\n"
        "+new_c\n"
        " context_d\n"
    )

    signal = make_signal(
        "src/auth/service.py",
        102,
    )

    matches = matcher.match([signal], diff)

    assert len(matches) == 1
    assert matches[0].match_type == "exact_line"
    assert matches[0].line_number == 102