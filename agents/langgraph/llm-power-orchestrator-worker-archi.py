"""Orchestrator-Worker Architecture
What is Orchestrator-Worker architecture?
The Orchestrator examines the request and available evidence and generates a list of tasks, such as:
- Investigate database connection failures.
- Investigate Kubernetes pod restarts.
- Investigate recent configuration changes.
- Investigate network connectivity.
Workers execute these tasks, and a synthesizer combines their findings into a final report.
"""
import operator

from langgraph.graph import StateGraph, START, END
from langchain_opeai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import TypeDict, Annotated, Literal
from langgraph.types import Send

llm = ChatOpenAI(
    model="gpt-4.5-min",
    temperature= 0
)

# Define the planning schema
Category = Literal[
    "database",
    "network",
    "deployment",
    "kubernetes",
    "configuration"
]

class InvestigationTask(BaseModel):
    category: Category
    instruction: str

class InvestigationPlan(BaseModel):
    tasks: list[InvestigationTask]

planner = llm.with_structured_output(
    InvestigationPlan,
    method="json_schema",
    strict=True
)

# Define Parent State and Worker State
class State(TypeDict):
    deployment_id: str
    query: str
    tasks: list[InvestigationTask]

    findings: Annotated[
        list[dict],
        operator.add
    ]

    final_report: str

class WorkerState(TypeDict):
    deployment_id: str
    task: InvestigationTask


#Create Orchestrator node
def orchestrator(state: State):
    plan = planner.invoke([
        {
            "role": "system",
            "content": """
                You are a CI/CD investigation planner.

                Break the incident into independent
                investigation tasks.

                Generate only necessary tasks.
                Generate between 1 and 5 tasks.

                Do not assume the root cause.
                Do not perform remediation.
            """
        },{
            "role": "user",
            "content": f"""
                Deployment: {state['deployment_id']}
                Incident: {state['query']}
            """
        }
    ])

    if not 1<=len(plan.task) <=5:
        raise ValueError("Invalid number of task")

    return {
        "task": plan.task
    }

# Assign workers dynamically

# def assign_workers(state: State):
#     return [
#         Send(
#             "worker",
#             {
#                 "deployment_id": state["deployment_id"],
#                 "task": task
#             }
#         )
#         for task in state["tasks"]
#     ]

# Both implementations do exactly the same thing.
def assign_workers(state: State):
    workers = []

    for task in state["tasks"]:
        worker = Send(
            "worker",
            {
                "deployment_id": state["deployment_id"],
                "task": task
            }
        )

        workers.append(worker)

    return workers

# If the LLM returns three tasks, assign_workers() returns three Send objects.
# [
#     Send("worker", database_input),
#     Send("worker", network_input),
#     Send("worker", deployment_input)
# ]


#Implement the Worker
MOCK_EVIDENCE = {
    "database": "100 out of 100 connections in use",
    "network": "Database endpoint is reachable",
    "deployment": "ERROR: Database connection timeout",
    "kubernetes": "All pods are running",
    "configuration": "No recent configuration changes"
}

def worker(state: WorkerState):
    task = state["task"]
    evidence = MOCK_EVIDENCE[task.category]

    response = llm.invoke(f"""
        You are a {task.category} specialist.

        Deployment: {state['deployment_id']}

        Investigation task:
        {task.instruction}

        Available evidence:
        {evidence}

        Analyze the evidence.
        Do not invent additional evidence.
        Identify any remaining uncertainty.
    """)

    return {
        "findings": [{
            "category": task.category,
            "evidence": evidence,
            "analysis": response.content
        }]
    }

# Create the synthesizer. The Synthesizer receives all the findings and generates a consolidated report.
def synthesizer(state: State):

    response = llm.invoke(f"""
        You are a senior CI/CD incident analyst.

        Deployment: {state['deployment_id']}

        Original request:
        {state['query']}

        Investigation findings:
        {state['findings']}

        Generate a consolidated report containing:

        1. Likely root cause
        2. Supporting evidence
        3. Remaining uncertainty
        4. Recommended next steps

        Do not invent evidence.
    """)

    return {
        "final_report": response.content
    }

#Build the graph
builder = StateGraph(State)
builder.add_node("orchestrator",orchestrator)
builder.add_node("worker", worker)
builder.add_node("synthesizer", synthesizer)

builder.add_edge(START, "orchestrator")
builder.add_conditional_edges(
    "orchestrator",
    assign_workers,
    ["worker"]
)

builder.add_edge("worker", "synthesizer")
builder.add_edge("syntehesizer", END)

graph = builder.compile()

result = graph.invoke(
    {
        "deployment_id": "DEP-101",
        "query": """
            Deployment failed with a database
            connection timeout.
            Investigate the possible causes.
        """,
        "tasks": [],
        "findings": [],
        "final_report": ""
    },
    config={
        "recursion_limit": 20,
        "max_concurrency": 3
    }
)

print(result["final_report"])