# models/evidence_record.py

from typing import Literal
import hashlib

from pydantic import BaseModel


EvidenceSource = Literal[
    "workflow",
    "job",
    "job_log",
    "git_diff",
    "stack_trace",
    "run_history",
    "failure_signal",
    "evidence_match",
]


class EvidenceRecord(BaseModel):
    # 被统一登记、可通过 ID 引用的一条证据
    # 统一的证据包装，被Evidencestore保存
    evidence_id: str  # 证据id
    source_type: EvidenceSource # 是日志、失败信号，还是匹配结果
    source_ref: str  # 来源位置
    content: str  # 证据内容，当前定义为字符串

    run_id: int | None = None  # 所属 workflow run
    head_sha: str | None = None  # 所属提交
    truncated: bool = False   # 原始证据是否截断

    @classmethod
    def create(
        cls,
        source_type: EvidenceSource,
        source_ref: str,
        content: str,
        truncated: bool = False,
        run_id: int | None = None,
        head_sha: str | None = None,
    ) -> "EvidenceRecord":

        payload = (
            f"{source_type}\0{source_ref}\0"
            f"{content}\0{truncated}\0{run_id}\0{head_sha}"
        )

        digest = hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()

        return cls(
            evidence_id=f"ev_{digest[:16]}",
            source_type=source_type,
            source_ref=source_ref,
            content=content,
            truncated=truncated,
            run_id=run_id,
            head_sha=head_sha,
        )
