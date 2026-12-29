from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
import operator

# 1. Shared graph state
class DeploymentState(TypedDict):
    services: list[str]
    results: Annotated[list[str], operator.add]

# 2. Indivisual worker state
class WorkerState(TypedDict):
    service: str

# 3. Discover services
def discover_services(state: DeploymentState) -> dict:
    return{
        "services": [
            "payment",
            "authentication",
            "database"
        ]
    }

# 4. Distribute work using send
def distribute_work(state: DeploymentState) -> list[Send]:
    return[
        Send("analyze_service", {"service": service})
        for service in state["services"]
    ]

# Also can write like below
# def distribute_work(state: DeploymentState) -> list[Send]:
#     tasks = []

#     for service in state["services"]:
#         tasks.append(
#             Send("analyze_service", {"service": service})
#         )

#     return tasks

# 5. Worker node
def analyze_service(state: WorkerState) -> dict:
    service = state["service"]

    return {"result": [f"{service} analysis completed"]}


# 6. Aggregate result
def aggregate(state: DeploymentState) -> dict:
    print("All services analyzed")
    print(state["services"])
    return {}


# 7 Build graph
builder = StateGraph(DeploymentState)

builder.add_node("discover_services", discover_services)
builder.add_node("analyze_service", analyze_service)
builder.add_node("aggregate", aggregate)

builder.add_edge(START, discover_services)
builder.add_conditional_edges(
    "discover_services",
    distribute_work
)
builder.add_edge("analyze_service", "aggregate")
builder.add_edge("aggregate", END)

graph = builder.compile()

#Execute
result = graph.invoke({
    "services": [],
    "results": []
})
print(result)