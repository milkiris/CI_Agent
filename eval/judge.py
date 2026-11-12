# eval/trajectory_eval.py
from pydantic import BaseModel, Field, ConfigDict


class JudgeScores(BaseModel):

    model_config = ConfigDict(extra="forbid")

    correctness: int | None = Field(
        default=None,
        ge=0,
        le=2,
    )

    groundedness: int | None = Field(
        default=None,
        ge=0,
        le=2,
    )

    completeness: int | None = Field(
        default=None,
        ge=0,
        le=2,
    )

    citation_support: int | None = Field(
        default=None,
        ge=0,
        le=2,
    )

    abstention_correctness: int | None = Field(
        default=None,
        ge=0,
        le=2,
    )

    reasoning: str


class LLMJudge:

    def __init__(self, llm_service):
        self.llm_service = llm_service


    async def evaluate(
        self,
        *,
        query: str,
        answer: str,
        reference_answer: str | None,
        evidence: list[str],
        category: str,
    ) -> JudgeScores:

        Judge_Prompt = f"""
            You are evaluating an enterprise knowledge agent.

            Question:
            {query}

            Reference answer:
            {reference_answer}

            Agent answer:
            {answer}

            Retrieved evidence:
            {evidence}

            Category:
            {category}

            Evaluate only semantic answer quality.

            Scoring:
            0 = fail
            1 = partially correct/supported
            2 = fully correct/supported

            Evaluate:

            1. Correctness
            Is the answer factually consistent with the reference answer?

            2. Groundedness
            Are the claims in the answer supported by the retrieved evidence?

            3. Completeness
            Does the answer address all important parts of the question?

            4. Citation Support
            Do the cited sources actually support the claims they are attached to?
            If citations are not available, return null.

            5. Abstention Correctness
            Only evaluate this for unanswerable cases.
            If the case is answerable, return null.

            Do NOT evaluate:
            - tool selection
            - number of tool calls
            - duplicate calls
            - trajectory
            - latency

            Return ONLY a JSON object with exactly these fields:

            {{
                "correctness": 0,
                "groundedness": 0,
                "completeness": 0,
                "citation_support": null,
                "abstention_correctness": null,
                "reasoning": "Brief explanation of the scores."
            }}

            Do not add additional fields.
            Do not rename any fields.
            Use "reasoning", not "rationale".
            """
        
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an impartial evaluator of "
                    "enterprise AI agent responses."
                ),
            },
            {
                "role": "user",
                "content": Judge_Prompt,
            },

        ]

        response = await self.llm_service.generate_json(
            messages=messages,
        )

        return JudgeScores.model_validate(response)
        