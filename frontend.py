import streamlit as st
from backend import chatbot
from langchain_core.messages import HumanMessage

CONFIG = {"configurable": {"thread_id": "thread-1"}}

if "message_history" not in st.session_state:
    st.session_state.message_history = []

st.title("LangGraph Chatbot")

for msg in st.session_state.message_history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Type here")

if user_input:
    # show user message
    st.session_state.message_history.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.write(user_input)

    # call chatbot
    response = chatbot.invoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=CONFIG
    )

    ai_msg = response["messages"][-1].content

    st.session_state.message_history.append(
        {"role": "assistant", "content": ai_msg}
    )

    with st.chat_message("assistant"):
        st.write(ai_msg)
