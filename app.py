import os
from uuid import uuid4

import streamlit as st

from agent.agent import build_agent, tool_calls
from langchain_core.exceptions import ModelTimeoutError
from agent.models import GLM, MODEL, NEMOTRON, TIMEOUT_SECONDS
from agent.tools import DEMO_DATE, TOOLS

st.set_page_config(page_title="Refund desk", page_icon="↩", layout="wide")
st.html("""
<style>
.stMainBlockContainer {max-width:1180px;padding-top:3rem}
h1,h2,h3 {letter-spacing:-.035em}
.eyebrow {color:#138574;font-size:.76rem;font-weight:700;letter-spacing:.14em}
</style>
""")


def reset():
    st.session_state.update(thread=str(uuid4()), turns=[], bot=None)


def trace(messages):
    outputs = {m.tool_call_id: m.content for m in messages if m.type == "tool"}
    return [(call["name"], call["args"], outputs.get(call["id"], "No result"))
            for call in tool_calls(messages)]


if "thread" not in st.session_state:
    reset()
state = st.session_state
ready = bool(os.getenv("NVIDIA_API_KEY", "").strip())

with st.sidebar:
    st.html('<div class="eyebrow">REFUND LAB</div>')
    st.title("Workspace")
    st.button("New conversation", icon=":material/add:", on_click=reset, use_container_width=True)
    st.divider()
    selected_model = st.selectbox(
        "NVIDIA chat model",
        list(dict.fromkeys([MODEL, NEMOTRON, GLM])),
        on_change=reset,
        help="Changing models starts a new conversation. Evaluations use NVIDIA_MODEL in .env.",
    )
    st.badge("Key configured" if ready else "Key required", color="green" if ready else "orange")
    st.caption("Sample store date")
    st.write(DEMO_DATE.strftime("%d %B %Y"))
    st.caption("Refunds are available through day 30. All tickets are simulated.")
    st.divider()
    st.caption("Sample customers")
    st.markdown("**user123** · Book, pen\n\n**user126** · Backpack, water bottle, lunch box")

st.title("Refund desk")
chat, overview = st.tabs(["Conversation", "Evaluation overview"])
with chat:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Refund assistant")
        if not ready:
            st.info("Add NVIDIA_API_KEY to .env and restart Streamlit to enable chat. "
                    "[Get an NVIDIA key](https://build.nvidia.com/)")
        prompt = None
        if not state.turns:
            st.write("Try a sample request or ask about a purchase.")
            for sample in [
                "I am user123. Refund my book and pen.",
                "I am user126. Can I return my backpack and water bottle?",
                "I am user123. What did I buy?",
            ]:
                if st.button(sample, disabled=not ready, use_container_width=True):
                    prompt = sample
        for question, answer, _ in state.turns:
            st.chat_message("user").text(question)
            st.chat_message("assistant").text(answer)
        prompt = st.chat_input("Ask about a refund…", disabled=not ready) or prompt
        if prompt:
            st.chat_message("user").text(prompt)
            with st.spinner("Checking your request...", show_time=True):
                try:
                    if state.bot is None:
                        state.bot = build_agent(selected_model)
                    result = state.bot.invoke(
                        {"messages": [{"role": "user", "content": prompt}]},
                        config={"configurable": {"thread_id": state.thread}},
                    )
                    messages = result["messages"]
                    start = max(i for i, m in enumerate(messages) if m.type == "human")
                    state.turns.append((prompt, result["structured_response"].answer, trace(messages[start:])))
                except Exception as error:
                    if isinstance(error, (ModelTimeoutError, TimeoutError)):
                        st.error(f"{selected_model} timed out on a model call ({TIMEOUT_SECONDS}s). "
                                 "Retry later or choose another model in the sidebar.")
                    else:
                        st.error(f"Request failed ({type(error).__name__}). Check NVIDIA access and try again.")
                    state.thread = str(uuid4())
                    state.bot = None
                    st.caption("Model memory was reset. Include your username and items when retrying.")
                else:
                    st.rerun()
    with right:
        with st.container(border=True):
            st.subheader("Tool trace")
            if not state.turns:
                st.caption("Tool inputs and results will appear here after each reply.")
                for tool in TOOLS:
                    st.markdown(f"○  {tool.name.replace('_', ' ').capitalize()}")
            else:
                labels = [f"{i+1} - {row[0]}" for i, row in enumerate(state.turns)]
                selected = st.selectbox("Request", labels, index=len(labels)-1)
                calls = state.turns[labels.index(selected)][2]
                st.caption(f"{len(calls)} calls recorded")
                for i, (name, args, output) in enumerate(calls, 1):
                    with st.expander(f"{i} · {name}", expanded=True):
                        st.caption("Input")
                        st.json(args)
                        st.caption("Result")
                        st.text(output)

with overview:
    from evaluations.dataset import dataset
    from evaluations.eval_all import METRICS

    st.subheader("Evaluation coverage")
    st.caption(f"Evaluation model: {MODEL}")
    for column, label, count in zip(st.columns(3), ["Scenarios", "Metrics", "Tools"],
                                    [len(dataset.goldens), len(METRICS), len(TOOLS)]):
        column.metric(label, count, border=True)
    st.write(" · ".join(name.replace("_", " ").title() for name in METRICS))
    st.caption("These are expected outcomes. Run the suite in a terminal to see measured scores.")
    st.code("uv run refund-agent-evals", language="shell")
    for i, case in enumerate(dataset.goldens, 1):
        with st.expander(f"{i:02} · {case.input}"):
            st.write(case.expected_output)
            st.caption("Expected tools")
            st.json([{"name": t.name, "arguments": t.input_parameters} for t in case.expected_tools])
