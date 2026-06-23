"""
LangGraph AI Agent with Mistral AI API + Memory
Asks ONLY the questions defined in PROMPT_TEMPLATE, in order.
"""

# ── install dependencies ──────────────────────────────────────────────────────
# pip install langgraph langchain-mistralai langchain-core

import os
from typing import TypedDict, Annotated, List, Optional
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_mistralai import ChatMistralAI

# ── Configuration ─────────────────────────────────────────────────────────────

MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "your-mistral-api-key-here")

# ── Prompt Template — ONLY these questions will be asked ─────────────────────

PROMPT_TEMPLATE = {
    "system": (
        "You are a structured interview agent. Your ONLY job is to ask the user "
        "the predefined questions one by one, in order. Do NOT ask any question "
        "that is not in the list. Do NOT deviate, skip, or add extra questions. "
        "After all questions are answered, provide a concise summary of the responses."
    ),
    "questions": [
        "What is your full name?",
        "What is your current role or job title?",
        "How many years of experience do you have in your field?",
        "What are your top 3 technical skills?",
        "Describe a challenging project you recently worked on.",
        "What is your preferred programming language and why?",
        "What are your short-term career goals (next 1–2 years)?",
        "Are you open to remote work, on-site, or hybrid arrangements?",
    ],
}

# ── Agent State ───────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[List, add_messages]   # full conversation history (memory)
    current_question_index: int               # tracks which question to ask next
    answers: List[dict]                       # stores {question, answer} pairs
    is_complete: bool                         # True when all questions answered


# ── LLM ───────────────────────────────────────────────────────────────────────

llm = ChatMistralAI(
    model="mistral-large-latest",
    mistral_api_key=MISTRAL_API_KEY,
    temperature=0.3,
)

# ── Node: greet ───────────────────────────────────────────────────────────────

def greet_node(state: AgentState) -> AgentState:
    """Send a welcome message and ask the first question."""
    first_q = PROMPT_TEMPLATE["questions"][0]
    greeting = (
        f"Hello! I'm your structured interview assistant. "
        f"I'll ask you {len(PROMPT_TEMPLATE['questions'])} questions.\n\n"
        f"Q1: {first_q}"
    )
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=greeting)],
        "current_question_index": 0,
    }


# ── Node: process_answer ──────────────────────────────────────────────────────

def process_answer_node(state: AgentState) -> AgentState:
    """
    Record the user's latest answer, then ask the next question.
    Memory: the full messages list is preserved across turns.
    """
    messages      = state["messages"]
    q_index       = state["current_question_index"]
    answers       = list(state["answers"])
    questions     = PROMPT_TEMPLATE["questions"]

    # The last message is the user's answer to the current question
    last_user_msg = next(
        (m.content for m in reversed(messages) if isinstance(m, HumanMessage)),
        ""
    )

    # Store answer
    answers.append({
        "question": questions[q_index],
        "answer":   last_user_msg,
    })

    next_index = q_index + 1

    # All questions answered → move to summary
    if next_index >= len(questions):
        return {
            **state,
            "messages":               messages,
            "current_question_index": next_index,
            "answers":                answers,
            "is_complete":            True,
        }

    # Ask the next question
    next_q   = questions[next_index]
    response = AIMessage(content=f"Q{next_index + 1}: {next_q}")

    return {
        **state,
        "messages":               messages + [response],
        "current_question_index": next_index,
        "answers":                answers,
        "is_complete":            False,
    }


# ── Node: summarize ───────────────────────────────────────────────────────────

def summarize_node(state: AgentState) -> AgentState:
    """
    Use Mistral to generate a professional summary of all answers.
    Uses full conversation history as memory context.
    """
    answers = state["answers"]

    # Build a structured recap for the LLM
    recap_lines = "\n".join(
        f"Q: {item['question']}\nA: {item['answer']}" for item in answers
    )
    summary_prompt = (
        f"Based on the following interview responses, write a concise professional "
        f"profile summary in 3–4 sentences:\n\n{recap_lines}"
    )

    # Include full history + summary request (this IS the memory)
    messages_for_llm = [
        SystemMessage(content=PROMPT_TEMPLATE["system"]),
        *state["messages"],
        HumanMessage(content=summary_prompt),
    ]

    summary_response = llm.invoke(messages_for_llm)

    final_msg = AIMessage(
        content=(
            "✅ Interview complete! Here's your profile summary:\n\n"
            + summary_response.content
            + "\n\n---\nThank you for your time!"
        )
    )

    return {
        **state,
        "messages": state["messages"] + [final_msg],
    }


# ── Router ────────────────────────────────────────────────────────────────────

def route_after_answer(state: AgentState) -> str:
    return "summarize" if state["is_complete"] else "wait_for_input"


# ── Build the Graph ───────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("greet",           greet_node)
    graph.add_node("process_answer",  process_answer_node)
    graph.add_node("summarize",       summarize_node)
    # "wait_for_input" is a virtual node — we just end the graph turn here
    # and resume on the next human message (LangGraph handles state persistence)

    graph.set_entry_point("greet")

    graph.add_edge("greet", END)  # pause; wait for user's first answer

    graph.add_conditional_edges(
        "process_answer",
        route_after_answer,
        {
            "summarize":      "summarize",
            "wait_for_input": END,          # pause; wait for next user message
        },
    )

    graph.add_edge("summarize", END)

    return graph.compile()


# ── In-Memory Checkpointer (simple dict-based memory) ─────────────────────────

class SimpleMemory:
    """Lightweight in-process memory store for agent state across turns."""

    def __init__(self):
        self._store: dict = {}

    def load(self, session_id: str) -> Optional[AgentState]:
        return self._store.get(session_id)

    def save(self, session_id: str, state: AgentState):
        self._store[session_id] = state


# ── CLI Runner ────────────────────────────────────────────────────────────────

def run_agent():
    app    = build_graph()
    memory = SimpleMemory()
    sid    = "session-001"          # unique session / user ID

    print("\n" + "=" * 60)
    print("  LangGraph + Mistral AI — Structured Interview Agent")
    print("=" * 60)
    print("Type your answers and press Enter. Type 'quit' to exit.\n")

    # ── Initial state ──────────────────────────────────────────
    state: AgentState = {
        "messages":               [],
        "current_question_index": 0,
        "answers":                [],
        "is_complete":            False,
    }

    # ── Greet + first question ─────────────────────────────────
    state = app.invoke(state, config={"configurable": {"thread_id": sid}})
    memory.save(sid, state)

    # Print the greeting / first question
    last_ai = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, AIMessage)),
        ""
    )
    print(f"\nAgent: {last_ai}\n")

    # ── Conversation loop ──────────────────────────────────────
    while not state["is_complete"]:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            print("\nSession ended.")
            break
        if not user_input:
            continue

        # Restore state, append user message, run process_answer node
        state = memory.load(sid)
        state["messages"] = state["messages"] + [HumanMessage(content=user_input)]

        # Manually invoke process_answer (entry point for subsequent turns)
        state = process_answer_node(state)

        if state["is_complete"]:
            state = summarize_node(state)

        memory.save(sid, state)

        # Print the latest AI message
        last_ai = next(
            (m.content for m in reversed(state["messages"]) if isinstance(m, AIMessage)),
            ""
        )
        print(f"\nAgent: {last_ai}\n")

    print("\n" + "=" * 60)
    print("Session complete. All answers stored in memory.")
    print("=" * 60)

    # ── Show stored answers ────────────────────────────────────
    final = memory.load(sid)
    if final:
        print("\n📋 Recorded Answers:")
        for i, item in enumerate(final["answers"], 1):
            print(f"  {i}. {item['question']}")
            print(f"     → {item['answer']}")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_agent()
