
# models/failure.py

from typing import Literal
from pydantic import BaseModel, Field


class StackFrame(BaseModel):
    # 保存异常堆栈中的文件、行号和函数名
    file: str
    line: int | None = None
    function: str | None = None


class FailureSignal(BaseModel):
    # 从日志中提取的一条失败现象
    signal_id: str     # 唯一标识一个失败信号，供后续引用

    source_job_id: int   # 表示信号来自哪个 GitHub Job

    category: Literal[      # 区分测试失败、收集阶段异常等
        "test_failure",
        "collection_error",
        "unknown",
    ]

    test_nodeid: str | None = None      # Pytest 完整测试 ID

    exception_type: str | None = None   # 例如 AssertionError、ValueError
    message: str | None = None          # 异常描述

    stack_frames: list[StackFrame] = Field(     # Traceback 中涉及的代码文件和行号
        default_factory=list
    )

    raw_excerpt: str        # 保留解析所依据的原始日志片段

    # 上游日志如果被截断，解析证据也可能不完整
    source_truncated: bool = False      # 表示日志证据是否可能不完整
