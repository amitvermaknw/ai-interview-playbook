"""Runtime Context"""
from typing import TypedDict
from dataclasses import dataclass

from langgraph.graph import StateGraph, START, END
from langgraph.runtime import Runtime


# 1. Graph state
class DeploymentState(TypedDict):
    deployment_id: str
    status: str


# 2. Runtime context
@dataclass(frozen=True)
class AppContext:
    user_id: str
    role: str


# 3. Graph node
def get_status(
    state: DeploymentState,
    runtime: Runtime[AppContext]
) -> dict:

    print(state["deployment_id"])

    print(runtime.context.user_id)
    print(runtime.context.role)

    return {"status": "failed"}


# 4. Build graph
builder = StateGraph(
    DeploymentState,
    context_schema=AppContext
)

builder.add_node("get_status", get_status)

builder.add_edge(START, "get_status")
builder.add_edge("get_status", END)

graph = builder.compile()


# 5. Execute
result = graph.invoke(
    {"deployment_id": "DEP-101"},
    context=AppContext(
        user_id="USR-101",
        role="developer"
    )
)

print(result)



"""ToolRuntime context for the tool"""
import os
from dataclasses import dataclass

from langchain.tools import tool, ToolRuntime
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from langgraph.graph import (
    StateGraph, MessagesState, START
)

from langgraph.prebuilt import ToolNode, tools_condition


# 1. Runtime context
@dataclass(frozen=True)
class AppContext:
    user_id: str
    role: str
    allowed_deployments: tuple[str, ...]


# 2. Deployment status tool
@tool
def get_status(
    deployment_id: str,
    runtime: ToolRuntime[AppContext]
) -> dict:
    """Get deployment status."""

    if deployment_id not in runtime.context.allowed_deployments:
        return {"error": "Access denied"}

    return {
        "deployment_id": deployment_id,
        "status": "failed"
    }


# 3. Protected logs tool
@tool
def get_logs(
    deployment_id: str,
    runtime: ToolRuntime[AppContext]
) -> str:
    """Retrieve production deployment logs."""

    context = runtime.context

    if deployment_id not in context.allowed_deployments:
        return "Access denied"

    if context.role not in ("admin", "support"):
        return "Access denied: insufficient permissions"

    return "ERROR: Database connection timeout"


# 4. Register tools
tools = [get_status, get_logs]


# 5. Initialize LLM
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"]
)

llm_with_tools = llm.bind_tools(tools)


# 6. Agent node
def agent(state: MessagesState) -> dict:

    response = llm_with_tools.invoke(
        state["messages"]
    )

    return {"messages": [response]}


# 7. Build graph
builder = StateGraph(
    MessagesState,
    context_schema=AppContext
)

builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")

graph = builder.compile()


# 8. Context supplied by authenticated backend
user_context = AppContext(
    user_id="USR-101",
    role="developer",
    allowed_deployments=("DEP-101",)
)


# 9. Execute graph
result = graph.invoke(
    {
        "messages": [
            HumanMessage(
                content="Why did deployment DEP-101 fail?"
            )
        ]
    },
    context=user_context,
    config={"recursion_limit": 10}
)

print(result["messages"][-1].content)