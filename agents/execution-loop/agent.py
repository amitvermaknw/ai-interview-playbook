"""minimal Agent Execution Loop with a max_steps guard."""

import json
from openai import OpenAI
from pydantic import BaseModel, Field, ConfigDict, ValidationError

client = OpenAI()

# 1. Validate model
class StatusArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    deployment_id: str

# 2. Python tool
def get_status(deployment_id: str) -> dict:
    return{
        "deployment_id": deployment_id,
        "status": "failed",
        "error": "Connection timeout"
    }

# 3. Tool Registry
tools = {
    "get_status": get_status
}

schemas = {
    "get_status": StatusArgs
}

#4. Tool definition sent to LLM
tool_definitions = [{
    "type": "function",
    "name": "get_status",
    "description": "Get deployment status by ID",
    "parameters": {
        "type": "object",
        "properties": {
            "deployment_id": {"type": "string"}
        },
        "requied": ["deployment_id"],
        "additionalProperties": False
    },
    "strict": True
}]

# 5. User Message
messages = [{
    "role": "user",
    "content": "Why did deployment DEP-101 fail?"
}]

# 6. Agent execution loop 
max_step = 5

for step in range(max_step):

    response = client.responses.create(
        model="gpt-5.4",
        input=messages,
        tools=tool_definitions
    )

    # Preserve the model response in history
    messages.extend(response.output)

    calls = [
        item for item in response.output if item.type== "function_call"
    ]

    # No tool calls -> final answer
    if not calls:
        print(response.output_text)
        break

    #execute each requested tool
    for call in calls:
        try:
            if call.name not in tools:
                raise ValueError("Unknow tool")

            args = json.loads(call.arguments)

            validated = schemas[call.name].model_validate(args)
            result = tools[call.name](**validated.model_dump())

        except (ValueError, ValidationError, TypeError) as error:
            result = {"error": str(error)}

        # Return the result to the LLM
        messages.append({
            "type": "function_call_output",
            "call_id": call.call_id,
            "outout": json.dump(result)
        })
else:
    print("Agent stopped: maximum steps reached")