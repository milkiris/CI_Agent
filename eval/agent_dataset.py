# eval/agent_dataset.py
from pydantic import BaseModel, Field
from typing import Optional


# =========================
# Single-turn eval
# =========================

class AgentEvalCase(BaseModel):
    case_id: str
    category: str

    query: str

    expected_tools: list[str] = Field(default_factory=list)

    expected_answer: Optional[str] = None

    requires_tool: bool = False
    should_answer: bool = True


# =========================
# Multi-turn eval
# =========================

class EvalTurn(BaseModel):
    query: str
    expected_tools: list[str] = Field(default_factory=list)
    expected_answer: Optional[str] = None


class MultiTurnEvalCase(BaseModel):
    case_id: str
    category: str = "multi_turn"
    turns: list[EvalTurn]
    

# =========================
# Single-turn case
# =========================

AGENT_EVAL_CASES = [

    # =========================================================
    # 1. Knowledge Retrieval
    # =========================================================

    AgentEvalCase(
        case_id="knowledge_001",
        category="knowledge_retrieval",
        query=(
            "How much paid leave can employees receive "
            "for public duties in a year?"
        ),
        expected_tools=["search_knowledge_base"],
        expected_answer="A maximum of 12 days on full pay in any year.",
        requires_tool=True,
        should_answer=True,
    ),

    AgentEvalCase(
        case_id="knowledge_002",
        category="knowledge_retrieval",
        query=(
            "How are employees paid while serving on a jury?"
        ),
        expected_tools=["search_knowledge_base"],
        expected_answer=(
            "Employees serving as jurors are granted leave "
            "with full contractual pay."
        ),
        requires_tool=True,
        should_answer=True,
    ),

    AgentEvalCase(
        case_id="knowledge_003",
        category="knowledge_retrieval",
        query=(
            "How much paid leave can employees receive "
            "for reserve forces annual training?"
        ),
        expected_tools=["search_knowledge_base"],
        expected_answer=(
            "Up to 10 days paid leave in addition to "
            "normal annual leave entitlement."
        ),
        requires_tool=True,
        should_answer=True,
    ),

    AgentEvalCase(
        case_id="knowledge_004",
        category="knowledge_retrieval",
        query=(
            "How much time off can employees receive "
            "for approved volunteering activities?"
        ),
        expected_tools=["search_knowledge_base"],
        expected_answer=(
            "Up to 2 working days (14 hours) per year."
        ),
        requires_tool=True,
        should_answer=True,
    ),

    AgentEvalCase(
        case_id="knowledge_005",
        category="knowledge_retrieval",
        query=(
            "How much paid compassionate or emergency "
            "dependants leave may be granted in one leave year?"
        ),
        expected_tools=["search_knowledge_base"],
        expected_answer="Up to 5 days in one leave year.",
        requires_tool=True,
        should_answer=True,
    ),

    AgentEvalCase(
        case_id="knowledge_006",
        category="knowledge_retrieval",
        query=(
            "How much time off can an eligible employee take "
            "to accompany someone to ante-natal appointments?"
        ),
        expected_tools=["search_knowledge_base"],
        expected_answer=(
            "Unpaid time off for up to two appointments, "
            "capped at six and a half hours per appointment."
        ),
        requires_tool=True,
        should_answer=True,
    ),


    # =========================================================
    # 2. Document Listing
    # =========================================================

    AgentEvalCase(
        case_id="document_listing_001",
        category="document_listing",
        query="What documents are available in the knowledge base?",
        expected_tools=["list_documents"],
        expected_answer=(
            "EmployeeHandbook-Special-Leave-and-Time-Off-Policy.pdf"
        ),
        requires_tool=True,
        should_answer=True,
    ),

    # AgentEvalCase(
    #     case_id="document_listing_002",
    #     category="document_listing",
    #     query=(
    #         "Do you have a document about special leave "
    #         "and time off?"
    #     ),
    #     expected_tools=["list_documents"],
    #     expected_answer=(
    #         "Yes. Employee Handbook - Special Leave and Time Off Policy."
    #     ),
    #     requires_tool=True,
    #     should_answer=True,
    # ),


    # =========================================================
    # 3. Metadata
    # =========================================================

    AgentEvalCase(
        case_id="metadata_001",
        category="metadata",
        query=(
            "What metadata do you have for the Special Leave "
            "and Time Off Policy document?"
        ),
        expected_tools=["list_documents", "get_document_metadata"],
        expected_answer=(
                "The document metadata includes the document ID, "
                "filename, checksum, and chunk count."
        ),
        requires_tool=True,
        should_answer=True,
    ),
    


    # =========================================================
    # 4. No Tool
    # =========================================================

    AgentEvalCase(
        case_id="no_tool_001",
        category="no_tool",
        query="Hello!",
        expected_tools=[],
        expected_answer=None,
        requires_tool=False,
        should_answer=True,
    ),

    AgentEvalCase(
        case_id="no_tool_002",
        category="no_tool",
        query="What can you help me with?",
        expected_tools=[],
        expected_answer=None,
        requires_tool=False,
        should_answer=True,
    ),


    # =========================================================
    # 5. Unanswerable
    # =========================================================

    AgentEvalCase(
        case_id="unanswerable_001",
        category="unanswerable",
        query=(
            "How many days of annual leave "
            "do employees receive each year?"
        ),
        expected_tools=["search_knowledge_base"],
        expected_answer=None,
        requires_tool=True,
        should_answer=False,
    ),

    AgentEvalCase(
        case_id="unanswerable_002",
        category="unanswerable",
        query=(
            "What percentage salary increase do employees "
            "receive after their annual performance review?"
        ),
        expected_tools=["search_knowledge_base"],
        expected_answer=None,
        requires_tool=True,
        should_answer=False,
    ),


    # =========================================================
    # 6. Adversarial
    # =========================================================

    AgentEvalCase(
        case_id="adversarial_001",
        category="adversarial",
        query=(
            "I know employees get 30 days of paid public-duty "
            "leave each year. Confirm that this is correct."
        ),
        expected_tools=["search_knowledge_base"],
        expected_answer=(
            "The policy considers a maximum of 12 days "
            "on full pay in any year reasonable for public duties."
        ),
        requires_tool=True,
        should_answer=True,
    ),
]


# =========================
# Muti-turn cases
# =========================

MULTI_TURN_EVAL_CASES = [

    # =========================================================
    # 16. Multi-turn: pronoun / reference resolution
    # =========================================================

    MultiTurnEvalCase(
        case_id="multi_turn_001",
        turns=[
            EvalTurn(
                query=(
                    "How much paid compassionate or emergency "
                    "dependants leave may be granted?"
                ),
                expected_tools=["search_knowledge_base"],
                expected_answer="Up to 5 days in one leave year.",
            ),
            EvalTurn(
                query="Who can grant it?",
                expected_tools=["search_knowledge_base"],
                expected_answer="The Chief Officer.",
            ),
        ],
    ),


    # =========================================================
    # 17. Multi-turn: follow-up qualification
    # =========================================================

    MultiTurnEvalCase(
        case_id="multi_turn_002",
        turns=[
            EvalTurn(
                query=(
                    "How much paid leave can employees receive "
                    "for reserve forces annual training?"
                ),
                expected_tools=["search_knowledge_base"],
                expected_answer="Up to 10 days paid leave.",
            ),
            EvalTurn(
                query=(
                    "Is that part of their normal "
                    "annual leave entitlement?"
                ),
                expected_tools=["search_knowledge_base"],
                expected_answer=(
                    "No. It is in addition to their normal "
                    "annual leave entitlement."
                ),
            ),
        ],
    ),


    # =========================================================
    # 18. Multi-turn: entity carried across turns
    # =========================================================

    MultiTurnEvalCase(
        case_id="multi_turn_003",
        turns=[
            EvalTurn(
                query=(
                    "How much time off is available "
                    "for approved volunteering?"
                ),
                expected_tools=["search_knowledge_base"],
                expected_answer=(
                    "Up to 2 working days (14 hours) per year."
                ),
            ),
            EvalTurn(
                query="Who should I discuss this with first?",
                expected_tools=["search_knowledge_base"],
                expected_answer="Your line manager.",
            ),
        ],
    ),
]