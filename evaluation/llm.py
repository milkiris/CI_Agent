import hashlib
import json
from openai import AuthenticationError, APIConnectionError, APITimeoutError
from errors.llm import LLMAuthenticationError, LLMTimeoutError, LLMUnavailableError
from generation.llm import LLMService


class EvaluationLLM:
    """One API request per inference; SDK transport retries remain separate."""
    def __init__(self, context):
        self.context = context
        self.service = LLMService()
        self.model = context.config.model_name

    async def chat_with_tools(self, messages, tools):
        self.context.llm_calls += 1
        self.context.prompt_version = hashlib.sha256(messages[0]["content"].encode()).hexdigest()
        kwargs = {}
        if tools:
            kwargs.update(tools=[{"type": "function", "function": t} for t in tools], tool_choice="auto")
        else:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            response = await self.service.client.chat.completions.create(model=self.model, messages=messages,
                temperature=self.context.config.temperature, **kwargs)
        except AuthenticationError as exc:
            raise LLMAuthenticationError("LLM authentication failed; check DEEPSEEK_API_KEY") from exc
        except APITimeoutError as exc:
            raise LLMTimeoutError("LLM provider timed out") from exc
        except APIConnectionError as exc:
            raise LLMUnavailableError("LLM provider connection failed") from exc
        if response.usage:
            self.context.usage.append(response.usage.model_dump())
        return response.choices[0].message

    async def generate_json(self, messages):
        message = await self.chat_with_tools(messages, [])
        if message.tool_calls:
            raise ValueError("Tool calls are forbidden")
        return json.loads(message.content)

    async def close(self):
        await self.service.client.close()
