import json


class ContextBuilder:

    def __init__(self, max_history_messages: int = 10, max_tool_result_length: int = 4000, max_context_tokens: int = 8000):
        self.max_history_messages = max_history_messages
        self.max_tool_result_length = max_tool_result_length
        self.max_context_tokens = max_context_tokens

    def truncate_history(self, history: list[dict]) -> list[dict]:

        return history[-self.max_history_messages:]

    def truncate_tool_result(self, result) -> str:

        if isinstance(result, str):
            text = result
        else:
            text = json.dumps(result, ensure_ascii=False, default=str)

        if len(text) <= self.max_tool_result_length:
            return text

        return (
            text[:self.max_tool_result_length]
            + "\n...[tool result truncated]"
        )

    def estimate_tokens(self, messages: list[dict]) -> int:
        text = json.dumps(messages, ensure_ascii=False, default=str)

        # 第一版用粗略估算即可
        return max(1, len(text) // 4)

    def build(self, system_prompt: str, history: list[dict], current_user_message: str) -> list[dict]:
        selected_history = self.truncate_history(history)
        
        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            *selected_history,
            {
                "role": "user",
                "content": current_user_message,
            },
        ]

        while (self.estimate_tokens(messages) > self.max_context_tokens and selected_history):
            # 优先删除最旧的 history
            selected_history.pop(0)

            messages = [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                *selected_history,
                {
                    "role": "user",
                    "content": current_user_message,
                },
            ]

        return messages