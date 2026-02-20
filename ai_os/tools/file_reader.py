import os

from tools.base import BaseTool

ALLOWED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MAX_CHARS = 5000


class FileReaderTool(BaseTool):
    name = "read_file"
    description = "Read the contents of a file within the project directory."
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file from the project root, e.g. 'agents/base.py'",
            }
        },
        "required": ["path"],
    }

    def execute(self, path: str) -> str:
        full_path = os.path.abspath(os.path.join(ALLOWED_DIR, path))

        if not full_path.startswith(ALLOWED_DIR):
            return "Error: path traversal not allowed"

        if not os.path.isfile(full_path):
            return f"Error: file not found: {path}"

        with open(full_path) as f:
            content = f.read(MAX_CHARS)

        if len(content) == MAX_CHARS:
            content += "\n... (truncated)"

        return content
