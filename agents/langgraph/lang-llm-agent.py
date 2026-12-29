"""LLM Integration and ToolNode"""

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

# 1. Define tools
@tool
def get_status(deployment_id: str) -> dict:
    """Get the current status of a deployment"""

    return {
        "deployment_id": deployment_id,
        "status": "failed"
    }

@tool
def get_logs(deployment_id: str) -> str:
    """Retrieve logs for the deployment"""

    return "Error: Database connection timeout"


@tool
def check_database()->dict:
    """Check database health and availability"""

    return {
        "status":"unavailable",
        "activate_connection": 100
    }

# 2. Register tools
tools = [get_status, get_logs, check_database]

# 3. Init LLM
llm = ChatOpenAI(model="gpt-5.4-mini")
llm_with_tool = llm.bind_tools(tools)

#4. Create LLM node
def agent(state: MessagesState) -> dict:
    response = llm_with_tool.invoke(
        state["messages"]
    )

    return {"messages": [response]}

# 5. build graph
builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edge("agent", tools_condition)
builder.add_edge("tools", "agent")

graph = builder.compile()

result = graph.invoke({
    "messages": [
        SystemMessage(
            content="You are a CI/CD troubleshooting agent. "
                    "Investigate deployment failures using "
                    "available tools before answering."
        ),
        HumanMessage(
            content="Why did deployment DEP-101 fail?"
        )
    ]
}, config={"recursion_limit": 20}
)

#Print conversation
for message in result["messages"]:
    message.pretty_print()