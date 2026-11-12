import pytest
from generation.llm import LLMService


@pytest.mark.asyncio
async def test_llm_generate():

    llm = LLMService()

    query = "How many days of annual leave do employees receive?"

    context = """
Employees receive 20 days of annual leave every year.
Employees may work remotely three days per week.
"""

    answer = await llm.generate(
        query=query,
        context=context
    )

    print("\nLLM Answer:")
    print(answer)

    assert isinstance(answer, str)
    assert len(answer) > 0
    assert "20" in answer
    
    
if __name__ == "__main__":
    import asyncio
    asyncio.run(test_llm_generate())