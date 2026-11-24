# tools/registry.py

from tools.base import BaseTool, ToolError
from pydantic import BaseModel

class ToolRegistry:

    def __init__(self, tools: list[BaseTool]):
        self._tools: dict[str, BaseTool] = {}

        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(
                    f"Duplicate tool name: {tool.name}"
                )

            self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def list_tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    async def invoke(
        self,
        tool_name: str,
        arguments: dict,
    ) -> BaseModel | ToolError:

        tool = self.get(tool_name)

        if tool is None:
            return ToolError(
                error_type="tool_not_found",
                message=f"Unknown tool: {tool_name}",
            )

        return await tool.invoke(arguments)