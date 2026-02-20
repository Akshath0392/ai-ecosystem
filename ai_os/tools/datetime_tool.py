from datetime import datetime, timezone

from tools.base import BaseTool


class DateTimeTool(BaseTool):
    name = "get_datetime"
    description = "Get the current date and time, or compute days until/since a date."
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["now", "days_until"],
                "description": "'now' returns current UTC datetime. 'days_until' computes days from today to target_date.",
            },
            "target_date": {
                "type": "string",
                "description": "Target date in YYYY-MM-DD format (required for 'days_until').",
            },
        },
        "required": ["action"],
    }

    def execute(self, action: str, target_date: str = None) -> str:
        now = datetime.now(timezone.utc)

        if action == "now":
            return now.strftime("%Y-%m-%d %H:%M:%S UTC (%A)")

        if action == "days_until":
            if not target_date:
                return "Error: target_date is required for 'days_until'"
            target = datetime.strptime(target_date, "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            )
            delta = (target - now).days
            return f"{delta} days from now ({target_date})"

        return f"Unknown action: {action}"
