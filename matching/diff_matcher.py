# matching/diff_matcher.py
# 核心工具， DiffMatcher 的任务是判断位置相关性（location correlation），不是判断因果关系（causation）
import re
from pathlib import PurePosixPath

from models.github import CommitDiff
from models.failure import FailureSignal
from models.evidence import EvidenceMatch


class DiffMatcher:

    HUNK_RE = re.compile(
        r"^@@ -(?P<old>\d+)"
        r"(?:,\d+)? "
        r"\+(?P<new>\d+)"
        r"(?:,\d+)? @@"
    )

    def normalize_path(self, path: str) -> str:
        """Normalize common path formats. 路径标准化"""

        path = path.replace("\\", "/")

        # Remove leading ./ segments
        while path.startswith("./"):
            path = path[2:]

        return str(PurePosixPath(path))

    def _paths_match(
        self,
        stack_path: str,
        changed_path: str,
    ) -> bool:
        """比较文件路径"""
        
        stack = self.normalize_path(stack_path)
        changed = self.normalize_path(changed_path)

        if stack == changed:
            return True

        # Example:
        # /home/runner/work/repo/repo/src/a.py
        #                            src/a.py
        #
        # Require a path-segment boundary.     
        if stack.endswith("/" + changed):    # 绝对路径，相对路径
            return True

        return False

    def extract_added_lines(
        self, patch: str
    ) -> set[int]:
        """Extract changed line numbers on new side."""

        added_lines = set()
        new_line = None

        for line in patch.splitlines():

            hunk = self.HUNK_RE.match(line)

            if hunk:
                new_line = int(hunk.group("new"))
                continue

            if new_line is None:
                continue

            if line.startswith("+"):
                added_lines.add(new_line)
                new_line += 1

            elif line.startswith("-"):
                # Deletion consumes an old-side line.
                pass

            elif line.startswith(" "):
                new_line += 1

            elif line.startswith("\\"):
                # "\ No newline at end of file"
                pass

        return added_lines

    def match(
        self,
        signals: list[FailureSignal],
        diff: CommitDiff | None,
    ) -> list[EvidenceMatch]:

        if diff is None:
            return []

        results = []

        # Precompute added lines for each changed file.
        changed_files = []

        for changed in diff.files:

            if changed.patch:
                added_lines = self.extract_added_lines(
                    changed.patch
                )
            else:
                added_lines = set()

            changed_files.append(
                (changed, added_lines)
            )

        for signal in signals:

            for changed, added_lines in changed_files:

                candidate_frames = [
                    frame
                    for frame in signal.stack_frames
                    if self._paths_match(
                        frame.file,
                        changed.filename,
                    )
                ]

                if not candidate_frames:
                    continue

                exact_frames = [
                    frame
                    for frame in candidate_frames
                    if (
                        frame.line is not None
                        and frame.line in added_lines
                    )
                ]

                if exact_frames:
                    matched_frame = exact_frames[0]
                    match_type = "exact_line"

                else:
                    matched_frame = candidate_frames[0]
                    match_type = "same_file"

                results.append(
                    EvidenceMatch(
                        signal_id=signal.signal_id,
                        file_path=changed.filename,
                        line_number=matched_frame.line,
                        match_type=match_type,
                        patch_available=changed.patch is not None,
                        evidence=(
                            changed.patch[:2000]
                            if changed.patch
                            else (
                                "Changed file reported without a patch"
                            )
                        ),
                    )
                )

        return results
