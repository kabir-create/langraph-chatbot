import uuid
import tempfile
import os
import streamlit as st

from dateutil import parser as date_parser
from langchain_core.messages import AIMessage, HumanMessage
from langraph_rag_backend import (
    chatbot,
    retrieve_all_threads,
    transcribe_audio_file,
    get_pending_tool_call,
    resume_after_hitl,
    cancel_hitl,
)

# ================= Page Config =================
st.set_page_config(
    page_title="Live Reservation Copilot",
    page_icon="🍽️",
    layout="centered",
)

# ================= Session Init =================
if "thread_id" not in st.session_state:
    threads = retrieve_all_threads()
    st.session_state["thread_id"] = threads[0] if threads else str(uuid.uuid4())

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "hitl_resolved" not in st.session_state:
    st.session_state["hitl_resolved"] = False

# ================= Sidebar =================
st.sidebar.title("🍽️ Reservation Copilot")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    new_id = str(uuid.uuid4())
    chatbot.invoke(
        {"messages": []},
        config={"configurable": {"thread_id": new_id}},
    )
    st.session_state["thread_id"] = new_id
    st.session_state["message_history"] = []
    st.session_state["hitl_resolved"] = False
    st.rerun()

st.sidebar.subheader("Past Conversations")
threads = retrieve_all_threads()

if threads:
    selected = st.sidebar.selectbox(
        "Select Conversation",
        threads,
        index=threads.index(st.session_state["thread_id"])
        if st.session_state["thread_id"] in threads
        else 0,
    )
    if selected != st.session_state["thread_id"]:
        st.session_state["thread_id"] = selected
        st.session_state["message_history"] = []
        st.session_state["hitl_resolved"] = False
        st.rerun()
else:
    st.sidebar.write("No previous conversations found.")

thread_key = st.session_state["thread_id"]
st.sidebar.divider()
st.sidebar.caption(f"🧵 Thread: `{thread_key[:8]}...`")

# ================= Restore Chat History =================
if not st.session_state["message_history"]:
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_key}})
    stored = state.values.get("messages", [])
    restored = []
    for msg in stored:
        if isinstance(msg, HumanMessage):
            restored.append({"role": "user", "content": msg.content})
        elif isinstance(msg, AIMessage) and msg.content:
            restored.append({"role": "assistant", "content": msg.content})
    st.session_state["message_history"] = restored

# ================= Chat UI =================
st.title("🍽️ Restaurant Reservation Assistant")
st.caption("Book a table by typing or speaking — I'll handle the rest.")

for msg in st.session_state["message_history"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ================= HITL Confirmation Card =================
# hitl_resolved gives one free pass after confirm/cancel so the card
# doesn't flash back on the immediate rerun before SQLite state settles.
if st.session_state["hitl_resolved"]:
    st.session_state["hitl_resolved"] = False
    pending = None
else:
    pending = get_pending_tool_call(thread_key)

if pending and pending["tool_name"] == "reserve_table":
    args = pending["args"]

    try:
        parsed_dt    = date_parser.parse(
            f"{args.get('date', '')} {args.get('time', '')}", fuzzy=True
        )
        display_date = parsed_dt.strftime("%A, %d %B %Y")
        display_time = parsed_dt.strftime("%I:%M %p")
    except Exception:
        display_date = args.get("date", "—")
        display_time = args.get("time", "—")

    st.divider()
    with st.container(border=True):
        st.subheader("📋 Confirm Your Reservation")
        st.caption("Please review the details before we lock in your booking.")

        col1, col2 = st.columns(2)
        with col1:
            st.metric("🏠 Restaurant", args.get("restaurant_name", "—"))
            st.metric("📅 Date", display_date)
        with col2:
            st.metric("⏰ Time", display_time)
            st.metric("👥 Guests", str(args.get("number_of_people", "—")))

        st.divider()
        col_confirm, col_cancel = st.columns(2)

        with col_confirm:
            if st.button("✅ Confirm Booking", use_container_width=True, type="primary"):
                with st.spinner("Confirming your reservation..."):
                    response = resume_after_hitl(thread_key)
                st.session_state["hitl_resolved"] = True
                st.session_state["message_history"].append(
                    {"role": "assistant", "content": response}
                )
                st.rerun()

        with col_cancel:
            if st.button("❌ Cancel", use_container_width=True):
                with st.spinner("Cancelling..."):
                    response = cancel_hitl(thread_key)
                st.session_state["hitl_resolved"] = True
                st.session_state["message_history"].append(
                    {"role": "assistant", "content": response}
                )
                st.rerun()

    st.divider()

# ================= Voice Input =================
st.subheader("🎤 Voice Input")
st.caption("Press **●** to record, press again to stop and transcribe.")

audio_value = st.audio_input("Record your reservation request", key="voice_recorder")

if audio_value is not None:
    with st.spinner("🔊 Transcribing your voice..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_value.getvalue())
            temp_path = tmp.name

        try:
            text = transcribe_audio_file(temp_path)
        except Exception as e:
            st.error(f"Transcription failed: {e}")
            text = ""
        finally:
            os.remove(temp_path)

    if text:
        st.info(f"🗣 **You said:** {text}")
        st.session_state["pending_voice"] = text
    else:
        st.warning("No speech detected. Please try again.")

st.divider()

# ================= Text / Voice Input =================
input_disabled = pending is not None

user_input = st.chat_input(
    "Confirm or cancel the booking above first..."
    if input_disabled
    else "Or type your message here...",
    disabled=input_disabled,
)

if not user_input and st.session_state.get("pending_voice") and not input_disabled:
    user_input = st.session_state.pop("pending_voice")


# ================= Chatbot Runner =================
def run_chatbot(user_text: str) -> str:
    """
    Stream user_text through LangGraph. Returns the assistant reply text,
    or empty string if the graph paused at the HITL interrupt.

    FIX — "Confirmed before approval" bug:
    The old fallback did `for msg in reversed(state.messages)` after streaming
    and returned the first AIMessage with content. When the graph paused at
    interrupt_before=["tools"], collected was empty, so the fallback found the
    PREVIOUS TURN'S confirmation message and rendered it immediately — making
    it look like the booking was confirmed before the user clicked anything.

    Fix: check state.next after streaming. If the graph is still paused
    (state.next contains "tools"), skip the fallback entirely and return "".
    The caller will detect the pending HITL and rerun to show the card.
    """
    config    = {"configurable": {"thread_id": thread_key}}
    collected = ""

    with st.chat_message("assistant"):
        placeholder = st.empty()

        for chunk, _ in chatbot.stream(
            {"messages": [HumanMessage(content=user_text)]},
            config=config,
            stream_mode="messages",
        ):
            if (
                isinstance(chunk, AIMessage)
                and chunk.content
                and not getattr(chunk, "tool_calls", None)
            ):
                collected += chunk.content
                placeholder.markdown(collected + "▌")

        placeholder.markdown(collected)

    # Only use fallback if graph actually completed — NOT if it paused at interrupt
    if not collected:
        state = chatbot.get_state(config)
        graph_is_paused = bool(state.next and "tools" in state.next)

        if not graph_is_paused:
            # Graph finished normally — find the final assistant message
            for msg in reversed(state.values.get("messages", [])):
                if isinstance(msg, AIMessage) and msg.content:
                    collected = msg.content
                    with st.chat_message("assistant"):
                        st.markdown(collected)
                    break
        # If paused: return "" — caller handles HITL card via st.rerun()

    return collected


# ================= Handle User Input =================
if user_input and not input_disabled:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    response = run_chatbot(user_input)

    new_pending = get_pending_tool_call(thread_key)

    if new_pending:
        # Graph paused for HITL — save any pre-interrupt text (usually empty)
        if response:
            st.session_state["message_history"].append(
                {"role": "assistant", "content": response}
            )
        # Rerun to render the confirmation card
        st.rerun()
    else:
        if response:
            st.session_state["message_history"].append(
                {"role": "assistant", "content": response}
            )