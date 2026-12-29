from pydantic import BaseModel, Field, ConfigDict, ValidationError

#Step1: Define expected tool arguments
class GetStatusArgs(BaseModel):
    mode_config = ConfigDict(extra="forbid", strict=True)
    deployment_id: str = Field(min_length=3)


#Step 2: Define the actual tool
def get_status(deployment_id: str) -> dict:
    return{
        "depoyment_id": deployment_id,
        "status": "failed"
    }


#step 3: Create tool registry
tool = {
    "get_status": get_status
}

#Step 4: Create validation registry
schemas = {
    "get_status": GetStatusArgs
}

#Step 5: Simulate LLM tool selection
tool_request = {
    "name": "get_status",
    "arguments": {
        "deployment_id": "DEP-101"
    }
}

#Step 6: Validate and execute
tool_name = tool_request["name"]

if tool_name in tool:
    raise ValueError("Unknow tool")

try:
    schema = schemas[tool_name]
    validate = schemas.model_validate(
        tool_request["arguments"]
    )

    function = tool[tool_name]

    result = function(**validate.model_dump())
    print(result)

except ValidationError as error:
    print("Invalid arguments:", error.errors())
