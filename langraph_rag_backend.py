from __future__ import annotations

import os
import sqlite3
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from dateutil import parser as date_parser

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


# =====================================================
# Groq Client (Whisper transcription only)
# =====================================================
@lru_cache(maxsize=1)
def get_groq_client():
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Missing 'openai' package. Install with: pip install openai"
        ) from exc

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GROQ_API_KEY environment variable.")

    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )


def transcribe_audio_file(
    file_path: str,
    model: str = "whisper-large-v3",
    language: str = "en",
) -> str:
    """Transcribe a local audio file using Groq Whisper. Returns plain text."""
    audio_path = Path(file_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    with audio_path.open("rb") as audio_file:
        transcription = get_groq_client().audio.transcriptions.create(
            file=audio_file,
            model=model,
            language=language,
        )
    return (transcription.text or "").strip()


# =====================================================
# DATABASE
# =====================================================
conn = sqlite3.connect("chatbot.db", check_same_thread=False)


def init_reservation_table():
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reservations (
            id TEXT PRIMARY KEY,
            restaurant_name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            number_of_people INTEGER NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()


init_reservation_table()


# =====================================================
# LLM
# =====================================================
def get_llm():
    if os.getenv("OPENAI_API_KEY"):
        print("[LLM] Using OpenAI gpt-4o-mini")
        return ChatOpenAI(api_key=os.getenv("OPENAI_API_KEY"), model="gpt-4o-mini")

    if os.getenv("GROQ_API_KEY"):
        print("[LLM] Using Groq llama-3.3-70b-versatile")
        return ChatOpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            model="llama-3.3-70b-versatile",
        )

    if os.getenv("OPENROUTER_API_KEY"):
        print("[LLM] Using OpenRouter meta-llama/llama-3.3-70b-instruct")
        return ChatOpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            model="meta-llama/llama-3.3-70b-instruct",
        )

    raise RuntimeError(
        "No LLM API key found. Set OPENAI_API_KEY, GROQ_API_KEY, or OPENROUTER_API_KEY."
    )


llm = get_llm()


# =====================================================
# Date/Time Parsing
# =====================================================
def parse_natural_datetime(date_str: str, time_str: str):
    try:
        parsed = date_parser.parse(f"{date_str} {time_str}", fuzzy=True)
        return parsed.date().isoformat(), parsed.time().strftime("%H:%M:%S")
    except Exception:
        return date_str, time_str


# =====================================================
# Tools
# =====================================================
@tool
def reserve_table(
    restaurant_name: str,
    date: str,
    time: str,
    number_of_people: int,
) -> str:
    """
    Reserve a table at a restaurant.
    Call this when the user wants to make a booking and all 4 details are known.

    Args:
        restaurant_name: Name of the restaurant.
        date: Date (e.g. 'tomorrow', '2025-01-15', 'Friday').
        time: Time (e.g. '7pm', '19:00').
        number_of_people: Number of guests.
    """
    parsed_date, parsed_time = parse_natural_datetime(date, time)
    reservation_id = str(uuid.uuid4())[:8].upper()

    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO reservations
        (id, restaurant_name, date, time, number_of_people, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            reservation_id,
            restaurant_name,
            parsed_date,
            parsed_time,
            number_of_people,
            datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()

    return (
        f"RESERVATION_CONFIRMED\n"
        f"Booking ID: {reservation_id}\n"
        f"Restaurant: {restaurant_name}\n"
        f"Date: {parsed_date}\n"
        f"Time: {parsed_time}\n"
        f"Guests: {number_of_people}"
    )


@tool
def get_reservation(reservation_id: str) -> str:
    """
    Retrieve an existing reservation by its booking ID.

    Args:
        reservation_id: The unique booking ID (e.g. 'A1B2C3D4').
    """
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, restaurant_name, date, time, number_of_people "
        "FROM reservations WHERE id = ?",
        (reservation_id.upper().strip(),),
    )
    row = cursor.fetchone()

    if not row:
        return f"No reservation found with ID: {reservation_id}"

    return (
        f"Booking ID: {row[0]}\n"
        f"Restaurant: {row[1]}\n"
        f"Date: {row[2]}\n"
        f"Time: {row[3]}\n"
        f"Guests: {row[4]}"
    )


@tool
def list_reservations() -> str:
    """List all existing reservations. Call when user asks to see all bookings."""
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, restaurant_name, date, time, number_of_people "
        "FROM reservations ORDER BY date, time"
    )
    rows = cursor.fetchall()

    if not rows:
        return "No reservations found."

    lines = [f"Found {len(rows)} reservation(s):\n"]
    for row in rows:
        lines.append(
            f"• [{row[0]}] {row[1]} — {row[2]} at {row[3]} for {row[4]} guest(s)"
        )
    return "\n".join(lines)


tools = [reserve_table, get_reservation, list_reservations]
llm_with_tools = llm.bind_tools(tools)


# =====================================================
# Message Sanitizer (Groq crash prevention)
# =====================================================
def _tool_message_content(msg: ToolMessage) -> str:
    """Safely extract string content from a ToolMessage regardless of format."""
    content = msg.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            c.get("text", "") if isinstance(c, dict) else str(c)
            for c in content
        )
    return str(content)


def sanitize_for_groq(messages: list[BaseMessage]) -> list[BaseMessage]:
    """
    Convert ToolMessages to HumanMessages and strip empty tool-call AIMessages
    before passing history to Groq. Groq crashes if it sees ToolMessage objects.
    """
    sanitized: list[BaseMessage] = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            content = _tool_message_content(msg)
            sanitized.append(HumanMessage(content=f"[Tool result]: {content}"))
        elif isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            if not msg.content:
                continue  # drop empty tool-call shell
            sanitized.append(AIMessage(content=msg.content))
        else:
            sanitized.append(msg)
    return sanitized


# =====================================================
# LangGraph State & Nodes
# =====================================================
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


SYSTEM_PROMPT = """You are a friendly and efficient restaurant reservation assistant.

## BOOKING FLOW:
1. Extract all 4 required details: restaurant_name, date, time, number_of_people.
2. If ALL 4 are present → call reserve_table immediately.
3. If any are missing → ask ONLY for the missing ones.

## CRITICAL RULES:
- You MUST call reserve_table when you have all 4 details. Never just say you will do it.
- Voice quirks: "for too"=2 people, "ate PM"=8 PM, "tommorrow"=tomorrow.
- For lookups: call get_reservation. For history: call list_reservations.
- Do NOT invent Booking IDs.
- If you see [Tool result]: RESERVATION_CANCELLED, tell the user their booking
  was not made and ask if they'd like to try again.
- If you see [Tool result] with reservation details, present them clearly.
"""


def chat_node(state: ChatState, config=None):
    system_message = SystemMessage(content=SYSTEM_PROMPT)
    clean_messages = sanitize_for_groq(state["messages"])
    response = llm_with_tools.invoke(
        [system_message, *clean_messages], config=config
    )
    return {"messages": [response]}


tool_node = ToolNode(tools)


def route_after_tools(state: ChatState) -> str:
    """
    Decide where to go after the tools node executes.

    FIX: We now check the most recent ToolMessage CONTENT, not the AIMessage
    tool_calls name. This is the critical fix for cancel not working:

    OLD (broken): checked AIMessage.tool_calls[0]["name"] == "reserve_table"
      → After cancel, the AIMessage still says "reserve_table" so it always
        routed to format_result_node, ignoring the cancellation entirely.

    NEW (correct): check what the ToolMessage actually contains:
      - "RESERVATION_CONFIRMED" → format_result_node (build confirmation, no LLM)
      - "RESERVATION_CANCELLED" → chat_node (LLM tells user it was cancelled)
      - anything else            → chat_node (lookup result, LLM summarises)
    """
    for msg in reversed(state["messages"]):
        if isinstance(msg, ToolMessage):
            content = _tool_message_content(msg)
            if "RESERVATION_CONFIRMED" in content:
                return "format_result_node"
            # CANCELLED or any lookup result → let LLM handle via chat_node
            return "chat_node"
    return "chat_node"


def format_result_node(state: ChatState) -> dict:
    """
    Build confirmation AIMessage from the reserve_table result WITHOUT calling LLM.
    Only reached when ToolMessage contains RESERVATION_CONFIRMED.
    """
    tool_content = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, ToolMessage):
            c = _tool_message_content(msg)
            if "RESERVATION_CONFIRMED" in c:
                tool_content = c
            break

    if not tool_content:
        return {"messages": [AIMessage(content="✅ Your reservation has been confirmed!")]}

    fields = {}
    for line in tool_content.strip().splitlines()[1:]:
        if ": " in line:
            key, val = line.split(": ", 1)
            fields[key.strip()] = val.strip()

    booking_id = fields.get("Booking ID", "—")
    restaurant  = fields.get("Restaurant", "—")
    date        = fields.get("Date", "—")
    time_val    = fields.get("Time", "—")
    guests      = fields.get("Guests", "—")

    try:
        parsed_dt    = date_parser.parse(f"{date} {time_val}", fuzzy=True)
        display_date = parsed_dt.strftime("%A, %d %B %Y")
        display_time = parsed_dt.strftime("%I:%M %p")
    except Exception:
        display_date = date
        display_time = time_val

    reply = (
        f"✅ **Reservation Confirmed!**\n\n"
        f"| Detail | Info |\n"
        f"|--------|------|\n"
        f"| 🎫 Booking ID | `{booking_id}` |\n"
        f"| 🏠 Restaurant | {restaurant} |\n"
        f"| 📅 Date | {display_date} |\n"
        f"| ⏰ Time | {display_time} |\n"
        f"| 👥 Guests | {guests} |\n\n"
        f"Your table is all set! Is there anything else I can help you with?"
    )

    return {"messages": [AIMessage(content=reply)]}


# =====================================================
# Graph Assembly
# =====================================================
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)
graph.add_node("format_result_node", format_result_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_conditional_edges(
    "tools",
    route_after_tools,
    {"format_result_node": "format_result_node", "chat_node": "chat_node"},
)
graph.add_edge("format_result_node", END)

chatbot = graph.compile(
    checkpointer=checkpointer,
    interrupt_before=["tools"],   # pause before ANY tool runs — HITL decides
)


# =====================================================
# HITL Helpers
# =====================================================

def get_pending_tool_call(thread_id: str) -> dict | None:
    """
    Returns the pending reserve_table args if graph is paused at interrupt, else None.
    Non-reserve_table interrupts (lookups) are auto-resumed transparently.
    """
    config = {"configurable": {"thread_id": thread_id}}
    state  = chatbot.get_state(config)

    if not state.next or "tools" not in state.next:
        return None

    for msg in reversed(state.values.get("messages", [])):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                if tc["name"] == "reserve_table":
                    return {
                        "tool_name":    tc["name"],
                        "args":         tc["args"],
                        "tool_call_id": tc["id"],
                    }
            # Not reserve_table — auto-resume (lookups should never be blocked)
            _auto_resume(thread_id)
            return None

    return None


def _auto_resume(thread_id: str) -> None:
    """Silently resume graph for non-booking tool calls."""
    config = {"configurable": {"thread_id": thread_id}}
    for _ in chatbot.stream(None, config=config, stream_mode="values"):
        pass


def resume_after_hitl(thread_id: str) -> str:
    """
    User confirmed — resume graph so reserve_table executes.
    Flow: tools → route_after_tools (CONFIRMED) → format_result_node → END.
    No LLM called after the tool so no Groq crash possible.
    """
    config = {"configurable": {"thread_id": thread_id}}
    final_response = ""

    for chunk, _ in chatbot.stream(None, config=config, stream_mode="messages"):
        if (
            isinstance(chunk, AIMessage)
            and chunk.content
            and not getattr(chunk, "tool_calls", None)
        ):
            final_response += chunk.content

    if not final_response:
        state = chatbot.get_state(config)
        for msg in reversed(state.values.get("messages", [])):
            if isinstance(msg, AIMessage) and msg.content:
                final_response = msg.content
                break

    return final_response or "✅ Your reservation has been confirmed!"


def cancel_hitl(thread_id: str) -> str:
    """
    User cancelled — inject a fake ToolMessage so the graph advances past tools,
    then resume. route_after_tools sees RESERVATION_CANCELLED → routes to
    chat_node → sanitize_for_groq converts ToolMessage to HumanMessage →
    LLM replies with a natural cancellation message. No crash, no loop.
    """
    config = {"configurable": {"thread_id": thread_id}}

    pending = get_pending_tool_call(thread_id)
    tool_call_id = pending["tool_call_id"] if pending else "cancelled"

    # Inject fake ToolMessage as if the tools node already ran and cancelled
    chatbot.update_state(
        config,
        {
            "messages": [
                ToolMessage(
                    content="RESERVATION_CANCELLED — the user chose not to proceed.",
                    tool_call_id=tool_call_id,
                )
            ]
        },
        as_node="tools",
    )

    # Resume: route_after_tools → chat_node → LLM replies naturally
    final_response = ""
    for chunk, _ in chatbot.stream(None, config=config, stream_mode="messages"):
        if (
            isinstance(chunk, AIMessage)
            and chunk.content
            and not getattr(chunk, "tool_calls", None)
        ):
            final_response += chunk.content

    if not final_response:
        state = chatbot.get_state(config)
        for msg in reversed(state.values.get("messages", [])):
            if isinstance(msg, AIMessage) and msg.content:
                final_response = msg.content
                break

    return (
        final_response
        or "❌ Booking cancelled. Your reservation was not made. Let me know if you'd like to try again."
    )


# =====================================================
# Thread Retrieval
# =====================================================
def retrieve_all_threads() -> list[str]:
    ordered_threads = []
    seen = set()
    for checkpoint in checkpointer.list(None):
        thread_id = checkpoint.config.get("configurable", {}).get("thread_id")
        if not thread_id:
            continue
        thread_key = str(thread_id)
        if thread_key in seen:
            continue
        seen.add(thread_key)
        ordered_threads.append(thread_key)
    return ordered_threads