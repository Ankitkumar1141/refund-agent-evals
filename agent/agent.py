from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langgraph.checkpoint.memory import InMemorySaver

from .models import MODEL, chat_model
from .objects import Answer
from .prompts import agent_system_prompt
from .tools import TOOLS


def build_agent(model_name=MODEL):
    return create_agent(
        model=chat_model(model_name),
        system_prompt=agent_system_prompt,
        tools=TOOLS,
        response_format=ToolStrategy(Answer),
        checkpointer=InMemorySaver(),
    )


def tool_calls(messages):
    names = {tool.name for tool in TOOLS}
    for message in messages:
        for call in getattr(message, "tool_calls", []) or []:
            if call["name"] in names:
                yield call
