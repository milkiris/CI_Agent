# tools/base.py

import asyncio
import logging
from abc import ABC, abstractmethod

from pydantic import BaseModel, ValidationError

# 工具遇到未预料的异常时，增加完整异常日志，方便排查；返回给调用方的仍是简短的通用错误说明。
logger = logging.getLogger(__name__)


class ToolError(BaseModel):
    error_type: str
    message: str


class ToolExecutionError(Exception):
    """Structured error raised by a tool adapter."""

    def __init__(
        self,
        error_type: str,
        message: str,
    ):
        super().__init__(message)
        self.error_type = error_type
        self.message = message


class BaseTool(ABC):
    name: str
    description: str

    args_schema: type[BaseModel]
    result_schema: type[BaseModel]

    timeout_seconds: float = 15.0


    async def invoke(
        self,
        arguments: dict,
    ) -> BaseModel | ToolError:

        # 1. Validate arguments
        try:
            validated_args = self.args_schema.model_validate(
                arguments
            )
        except ValidationError:
            return ToolError(
                error_type="validation_error",
                message="Invalid tool arguments",
            )

        # 2. Execute tool
        try:
            result = await asyncio.wait_for(
                self.execute(validated_args),
                timeout=self.timeout_seconds,
            )

        except asyncio.CancelledError:
            raise

        except TimeoutError:
            return ToolError(
                error_type="timeout",
                message="Tool execution timed out",
            )

        except ToolExecutionError as e:
            return ToolError(
                error_type=e.error_type,
                message=e.message,
            )

        except Exception:
            logger.exception("Unexpected tool failure: %s", self.name)
            return ToolError(
                error_type="execution_error",
                message="Tool execution failed",
            )

        # 3. Validate result
        try:
            validated_result = (
                self.result_schema.model_validate(result)
            )
        except ValidationError:
            return ToolError(
                error_type="result_validation_error",
                message="Invalid tool result",
            )

        return validated_result

    @abstractmethod
    async def execute(
        self,
        arguments: BaseModel,
    ) -> BaseModel:
        ...

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args_schema.model_json_schema(),
        }
