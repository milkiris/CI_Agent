# tools/base.py
from abc import ABC, abstractmethod
from pydantic import BaseModel, ValidationError

import json
import asyncio
from observability.tracing import get_tracer
from opentelemetry.trace import Status, StatusCode

tracer = get_tracer(__name__)


class ToolError(BaseModel):
    error_type: str
    message: str
        
class BaseTool(ABC):
    name: str
    description: str
    args_schema:  type[BaseModel]
    result_schema:  type[BaseModel]
    
    async def invoke(self, arguments: dict) -> BaseModel | ToolError:
        #  invoke() 中间负责安全检查
        with tracer.start_as_current_span("tool.invoke") as span:
            span.set_attribute("tool.name", self.name)

            # 默认未成功
            span.set_attribute("tool.success", False)
            
            # TODO: Redact sensitive arguments before exporting traces.
            span.set_attribute(
                "tool.arguments",
                json.dumps(
                    arguments,
                    ensure_ascii=False
                )
            )
            
            # -------------------------
            # 1. Validate arguments
            # -------------------------
            try:
                validated_args = self.args_schema.model_validate(arguments)

            except ValidationError as e:
                span.set_attribute("tool.error_type", "validation_error")
                
                span.record_exception(e)
                span.set_status(
                    Status(StatusCode.ERROR,"tool argument validation failed")
                )
                            
                return ToolError(
                    error_type="validation_error",
                    message=str(e), # 可能泄露内部信息
                )
            
            # -------------------------
            # 2. Execute tool
            # -------------------------  
            try:
                result =  await self.execute(validated_args)
           
            except asyncio.CancelledError:
                span.set_attribute("tool.error_type", "cancelled")

                span.set_status(
                    Status(StatusCode.ERROR, "Tool execution cancelled")
                )

                # 必须继续传播取消信号
                raise
                 
            except Exception as e:
                span.set_attribute("tool.error_type", "execution_error")
                
                span.record_exception(e)
                span.set_status(
                    Status(StatusCode.ERROR, "tool execution failed")
                )
                
                return ToolError(
                    error_type="execution_error",
                    message=str(e), # 可能泄露内部信息
                )
                
            # -------------------------
            # 3. Validate result
            # -------------------------
            try:
                validated_result = self.result_schema.model_validate(result)

            except ValidationError as e:
                span.set_attribute("tool.error_type", "result_validation_error")
                
                span.record_exception(e)
                span.set_status(
                    Status(
                        StatusCode.ERROR,
                        "tool result validation failed",
                    )
                )
                
                return ToolError(
                    error_type="result_validation_error",
                    message=str(e)
                )
                
            span.set_attribute("tool.success", True)
            return validated_result
    
                
      
    @abstractmethod
    async def execute(self, arguments: BaseModel) -> BaseModel:
        pass

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args_schema.model_json_schema(),
        }