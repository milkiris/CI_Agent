
# parsers/pytest_parser.py
# 核心工具
import hashlib
import re
from dataclasses import dataclass

from models.failure import FailureSignal, StackFrame


@dataclass
class FailureBlock:
    kind: str   # pytest 失败类型
    title: str      # 失败详情块标题
    content: str    # 对应失败详情


class PytestLogParser:

    ANSI_RE = re.compile(       # 去除终端颜色字符
        r"\x1b(?:\[[0-?]*[ -/]*[@-~])"
    )

    TIMESTAMP_RE = re.compile(      # 移除 GitHub 日志时间戳
        r"^\d{4}-\d{2}-\d{2}T"
        r"\d{2}:\d{2}:\d{2}"
        r"(?:\.\d+)?Z\s+"
    )

    SECTION_RE = re.compile(        # 定位 pytest 章节
        r"^=+\s*(FAILURES|ERRORS|"
        r"short test summary info)\s*=+$",
        re.IGNORECASE,
    )

    BLOCK_RE = re.compile(      # 识别单个测试失败块
        r"^_{3,}\s+(.+?)\s+_{3,}$"
    )

    SUMMARY_RE = re.compile(        # 提取失败测试 nodeid
        r"^(FAILED|ERROR)\s+(\S+)"
        r"(?:\s+-\s+.*)?$"
    )

    FRAME_RE = re.compile(      # 提取堆栈
        r"(?P<file>(?:[A-Za-z]:)?[^\s:]+\.py)"
        r":(?P<line>\d+)"
        r"(?::\s*in\s+(?P<function>[^\s]+))?"
    )

    EXCEPTION_RE = re.compile(   # 提取异常
        r"^E\s+"
        r"(?P<type>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
        r"(?:Error|Exception|Exit|Interrupt))"
        r"(?::\s*(?P<message>.*))?$"
    )

    def normalize(self, content: str) -> str:
        """Remove ANSI codes and GitHub timestamps."""

        content = self.ANSI_RE.sub("", content)

        lines = []

        for line in content.splitlines():       # content.splitlines()将多行字符串拆成列表
            line = self.TIMESTAMP_RE.sub("", line)      # re.sub()表示把所有符合正则的片段替换成空字符串。
            lines.append(line)

        return "\n".join(lines)

    def _extract_summary(self, content: str):
        """Extract FAILED/ERROR node IDs."""

        results = []
        in_summary = False

        for line in content.splitlines():
            section = self.SECTION_RE.match(line.strip())

            if section:
                in_summary = (
                    section.group(1).lower()
                    == "short test summary info"
                )
                continue

            if not in_summary:
                continue

            match = self.SUMMARY_RE.match(line.strip())

            if match:
                results.append(
                    (match.group(1), match.group(2))
                )

        return results

    def _extract_blocks(
        self, content: str
    ) -> list[FailureBlock]:
        """Extract individual pytest failure blocks."""

        blocks = []
        current_kind = None   # 当前位于 FAILURES 还是 ERRORS
        current_title = None    # 当前正在收集哪个测试的详情  
        buffer = []             # 当前失败块的日志行

        def flush():
            if current_title is not None:
                blocks.append(
                    FailureBlock(
                        kind=current_kind,
                        title=current_title,
                        content="\n".join(buffer),
                    )
                )

        for line in content.splitlines():
            section = self.SECTION_RE.match(line.strip())

            if section:
                flush()
                current_title = None
                buffer = []

                name = section.group(1).lower()

                if name == "failures":
                    current_kind = "FAILED"
                elif name == "errors":
                    current_kind = "ERROR"
                else:
                    current_kind = None

                continue

            if current_kind is None:
                continue

            # Other pytest section, e.g. warnings
            if re.match(r"^=+\s+\S.*\s+=+$", line.strip()):
                flush()
                current_title = None
                current_kind = None
                buffer = []
                continue

            match = self.BLOCK_RE.match(line.strip())

            if match:
                flush()
                current_title = match.group(1)
                buffer = []
                continue

            if current_title is not None:
                buffer.append(line)

        flush()
        return blocks

    def _extract_frames(
        self, text: str
    ) -> list[StackFrame]:

        frames = []
        seen = set()

        for line in text.splitlines():
            match = self.FRAME_RE.search(line.strip())

            if not match:
                continue

            frame = StackFrame(
                file=match.group("file"),
                line=int(match.group("line")),
                function=match.group("function"),
            )

            key = (
                frame.file,
                frame.line,
                frame.function,
            )

            if key not in seen:
                frames.append(frame)
                seen.add(key)
                # 真实 traceback 里，同一个文件、行号和函数可能因递归调用而重复出现。当前实现会去掉重复项，因此输出并不能完整保留调用链。
                # 对于 Day 4 的文件关联可能足够，但如果要做精确 traceback 分析，就值得保留原始顺序和重复调用。

        return frames

    def _extract_exception(self, text: str):
        """Extract an explicitly reported exception.提取异常类型和错误消息"""

        exception_type = None
        message = None

        for line in text.splitlines():
            stripped = line.strip()

            match = self.EXCEPTION_RE.match(stripped)

            if match:
                exception_type = match.group("type")
                message = match.group("message")

            elif stripped.startswith("E   assert "):
                # Pytest assertion details do not always
                # explicitly state the exception class.
                message = stripped[4:].strip()

        return exception_type, message

    def _make_id(
        self,
        job_id: int,
        nodeid: str | None,
        index: int,
        excerpt: str,
    ) -> str:

        payload = (
            f"{job_id}:{nodeid}:{index}:{excerpt}"
        )

        digest = hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()[:16]

        return f"sig_{digest}"

    def _match_block(
        self,
        kind: str,
        nodeid: str,
        blocks: list[FailureBlock],
        used_blocks: set[int],
    ) -> FailureBlock | None:
        """
        Match a summary nodeid to a pytest failure block.

        Rules:
        1. Prefer exact full nodeid match.
        2. Fall back to exact test-name match only if unique.
        3. Reject ambiguous matches.
        4. Never fall back to an unrelated block.
        """

        # Example:
        # tests/test_auth.py::TestLogin::test_invalid
        # -> test_invalid
        test_name = nodeid.split("::")[-1]

        available = [
            (index, block)
            for index, block in enumerate(blocks)
            if index not in used_blocks
            and block.kind == kind
        ]

        # 1. Exact full-nodeid match
        full_matches = [
            (index, block)
            for index, block in available
            if block.title.strip() == nodeid
        ]

        if len(full_matches) == 1:
            index, block = full_matches[0]
            used_blocks.add(index)
            return block

        if len(full_matches) > 1:
            return None

        # 2. Exact test-name match
        name_matches = [
            (index, block)
            for index, block in available
            if block.title.strip() == test_name
        ]

        if len(name_matches) == 1:
            index, block = name_matches[0]
            used_blocks.add(index)
            return block

        # 3. No match or ambiguous match
        return None

    def parse(
        self,
        job_id: int,
        content: str,
        truncated: bool = False,
    ) -> list[FailureSignal]:

        normalized = self.normalize(content)

        summaries = self._extract_summary(normalized)
        blocks = self._extract_blocks(normalized)

        signals = []
        used_blocks = set()

        for index, (kind, nodeid) in enumerate(summaries):

            block = self._match_block(
                kind=kind,
                nodeid=nodeid,
                blocks=blocks,
                used_blocks=used_blocks,
            )

            excerpt = (
                block.content
                if block is not None
                else f"{kind} {nodeid}"
            )

            exception_type, message = (
                self._extract_exception(excerpt)
            )

            frames = self._extract_frames(excerpt)

            category = (
                "collection_error"
                if kind == "ERROR"
                else "test_failure"
            )

            signals.append(
                FailureSignal(
                    signal_id=self._make_id(
                        job_id, nodeid, index, excerpt
                    ),
                    source_job_id=job_id,
                    category=category,
                    test_nodeid=nodeid,
                    exception_type=exception_type,
                    message=message,
                    stack_frames=frames,
                    raw_excerpt=excerpt[:8000],
                    source_truncated=truncated,
                )
            )

        return signals
