import json
import re

def load_json(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


raw_data = load_json("file_path.json")

def parse_ansible_log(raw_log: str) -> list[dict]:

    failures = []
    current_task = None

    for line in raw_log.splitlines():
        task_match = re.search(
            r"TASK \[(.*?)\]"
        )

        if task_match:
            current_task = task_match.group(1)

        failure_match = re.search(
            r"fatal: \[(.*?)\]: FAILED! => (.*)",
            line
        )

        if failure_match:

            host = failure_match.group(1)
            raw_error = failure_match.group(2)

            try:
                error_data = json.loads(raw_error)
                error_message = error_data.get("msg", raw_error)

            except json.JSONDecodeError:
                error_message = raw_error

            failures.append({
                "source": "ansible",
                "host": host,
                "failed_task": current_task,
                "error_message": error_message,
                "status": "failed"
            })

    return failures