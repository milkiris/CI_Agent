# tools/registry.py
# LLM 能调用的 Python 能力白名单
from tools.base import BaseTool


class ToolRegistry:

    def __init__(self, tools: list[BaseTool]):
        self._tools = {tool.name: tool for tool in tools}

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)
    
    def names(self) -> list[str]:
        return list(self._tools.keys())

    def list_tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    async def invoke(self, tool_name: str, arguments: dict):
        tool = self.get(tool_name)

        if tool is None:
            return {
                "error_type": "tool_not_found",
                "message": f"Unknown tool: {tool_name}",
            }

        return await tool.invoke(arguments)
    
