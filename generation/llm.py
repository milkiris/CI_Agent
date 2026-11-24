# generation/llm.py
from openai import AsyncOpenAI
import asyncio
import os
import json
from openai import APITimeoutError, RateLimitError, APIStatusError, BadRequestError
from errors.provider import ProviderTimeoutError, ProviderUnavailableError

from core.config import LLM_MAX_ATTEMPTS, LLM_RETRY_BASE_DELAY

from observability.tracing import get_tracer
from opentelemetry.trace import Status, StatusCode

tracer = get_tracer(__name__)

SYSTEM_PROMPT = """
You are a helpful assistant.
Answer the user's question based only on the provided context.
If the answer cannot be found in the context, say that you do not know.
"""


class LLMService:
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com"
        )
        self.model = "deepseek-v4-flash"
    
    async def generate_json(self, messages: list[dict]) -> dict:
        response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    response_format={"type": "json_object"},
                )
        content = response.choices[0].message.content
        
        # print("RAW LLM CONTENT:")
        # print(repr(content))
        
        return json.loads(content)
        


    async def chat_with_tools(self, messages: list[dict], tools: list[dict]):
        
        with tracer.start_as_current_span("llm.chat_with_tools") as span:
            span.set_attribute("llm.model", self.model)
            span.set_attribute("llm.message_count", len(messages))
            span.set_attribute("llm.tool_count", len(tools))
            formatted_tools = [{"type": "function", "function": tool} for tool in tools]
            
            try:
                for attempt in range(LLM_MAX_ATTEMPTS):
                    try:
                        response = await self.client.chat.completions.create(
                                        model=self.model,
                                        messages=messages,
                                        tools=formatted_tools,
                                        tool_choice="auto"
                                    )
                        span.set_attribute("llm.attempts", attempt + 1)
                        span.set_attribute("llm.retry_count", attempt)
                        
                        # Token usage
                        if response.usage:
                            span.set_attribute("llm.input_tokens", response.usage.prompt_tokens)
                            span.set_attribute("llm.output_tokens", response.usage.completion_tokens)

                            span.set_attribute("llm.total_tokens", response.usage.total_tokens)
                            
                        choice = response.choices[0]
                        message = choice.message

                        if choice.finish_reason:
                            span.set_attribute(
                                "llm.finish_reason",
                                choice.finish_reason,
                            )
                            
                        span.set_attribute("llm.has_tool_calls", bool(message.tool_calls))
                        
                        return message
                    
                    except BadRequestError:
                        # 400: request 本身有问题
                        # retry 没意义
                        raise
                    
                    except APITimeoutError as exc:
                        span.add_event(
                            "llm.retry",
                            {
                                "retry.reason": "timeout",
                                "retry.attempt": attempt + 1,
                            },
                        )
                        
                        if attempt == LLM_MAX_ATTEMPTS - 1:
                            # 最后一次attempt
                            raise ProviderTimeoutError(
                                "LLM provider timed out after retries."
                            ) from exc

                        await self._backoff(attempt)
                    
                    except RateLimitError as exc:
                        span.add_event(
                            "llm.retry",
                            {
                                "retry.reason": "rate_limit",
                                "retry.attempt": attempt + 1,
                            },
                        )
                        
                        if attempt == LLM_MAX_ATTEMPTS - 1:
                            raise ProviderUnavailableError(
                                "LLM rate limit exceeded after retries."
                            ) from exc

                        await self._backoff(attempt)
                    
                    except APIStatusError as exc:

                        if 500 <= exc.status_code < 600:
                            span.add_event(
                                "llm.retry",
                                {
                                    "retry.reason": "server_error",
                                    "retry.attempt": attempt + 1,
                                    "http.status_code": exc.status_code,
                                },
                            )
                            if attempt == LLM_MAX_ATTEMPTS - 1:
                                raise ProviderUnavailableError(
                                    f"LLM provider returned {exc.status_code} "
                                    "after retries."
                                ) from exc

                            await self._backoff(attempt)

                        else:
                            raise
            except Exception as exc:
                span.record_exception(exc)
                span.set_status(
                    Status(
                        StatusCode.ERROR,
                        str(exc),
                    )
                )
                
                raise


    async def _backoff(self, attempt: int):
        delay = LLM_RETRY_BASE_DELAY * (2 ** attempt)  # Exponential Backoff（指数退避）
        await asyncio.sleep(delay)
    
    def build_messages(self, query: str, context: str):

        user_prompt = f"""
                        Context: {context}
                        Question: {query}
                        """

        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]

    async def generate(self, query: str, context: str) -> str:
        
        messages = self.build_messages(query, context)
        response = await self.client.chat.completions.create(model=self.model, 
                                                             messages=messages, 
                                                             extra_body={"thinking": {"type": "disabled"}})

        return response.choices[0].message.content