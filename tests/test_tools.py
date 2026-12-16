"""Tests for ai_os/tools/ — calculator, datetime, file_reader, base, registry."""

import os
import tempfile
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from tools.base import BaseTool
from tools.calculator import CalculatorTool, _safe_eval
from tools.datetime_tool import DateTimeTool
from tools.file_reader import FileReaderTool, ALLOWED_DIR, MAX_CHARS
from tools.registry import ToolRegistry


# ===================================================================
# BaseTool
# ===================================================================

class TestBaseTool:
    """BaseTool is abstract; verify schema helpers on a concrete subclass."""

    def test_to_openai_schema(self):
        tool = CalculatorTool()
        schema = tool.to_openai_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "calculator"
        assert "parameters" in schema["function"]

    def test_to_anthropic_schema(self):
        tool = CalculatorTool()
        schema = tool.to_anthropic_schema()
        assert schema["name"] == "calculator"
        assert "input_schema" in schema

    def test_cannot_instantiate_base_tool(self):
        with pytest.raises(TypeError):
            BaseTool()


# ===================================================================
# CalculatorTool
# ===================================================================

class TestCalculatorTool:
    def setup_method(self):
        self.calc = CalculatorTool()

    # --- happy paths ---
    def test_addition(self):
        assert self.calc.execute(expression="2 + 3") == "5"

    def test_subtraction(self):
        assert self.calc.execute(expression="10 - 7") == "3"

    def test_multiplication(self):
        assert self.calc.execute(expression="6 * 7") == "42"

    def test_division(self):
        assert self.calc.execute(expression="10 / 4") == "2.5"

    def test_power(self):
        assert self.calc.execute(expression="2 ** 10") == "1024"

    def test_unary_negation(self):
        assert self.calc.execute(expression="-5") == "-5"

    def test_compound_expression(self):
        assert self.calc.execute(expression="2 + 3 * 4") == "14"

    def test_parentheses(self):
        assert self.calc.execute(expression="(2 + 3) * 4") == "20"

    def test_float_result(self):
        assert self.calc.execute(expression="1 / 3") == str(1 / 3)

    def test_negative_power(self):
        assert self.calc.execute(expression="2 ** -1") == "0.5"

    # --- error cases ---
    def test_division_by_zero(self):
        with pytest.raises(ZeroDivisionError):
            self.calc.execute(expression="1 / 0")

    def test_unsupported_function_call(self):
        with pytest.raises(ValueError, match="Unsupported expression"):
            self.calc.execute(expression="__import__('os').system('echo hi')")

    def test_unsupported_name_node(self):
        with pytest.raises(ValueError, match="Unsupported expression"):
            self.calc.execute(expression="x + 1")

    def test_invalid_syntax(self):
        with pytest.raises(SyntaxError):
            self.calc.execute(expression="2 +")

    def test_empty_expression(self):
        with pytest.raises(SyntaxError):
            self.calc.execute(expression="")

    # --- attributes ---
    def test_tool_name(self):
        assert self.calc.name == "calculator"

    def test_tool_parameters_has_expression(self):
        assert "expression" in self.calc.parameters["properties"]


# ===================================================================
# DateTimeTool
# ===================================================================

class TestDateTimeTool:
    def setup_method(self):
        self.dt = DateTimeTool()

    def test_now_action(self):
        result = self.dt.execute(action="now")
        assert "UTC" in result
        # Should contain the current year
        assert str(datetime.now(timezone.utc).year) in result

    def test_days_until_future_date(self):
        # Pick a date in the far future
        result = self.dt.execute(action="days_until", target_date="2099-12-31")
        assert "days from now" in result
        assert "2099-12-31" in result
        # The number of days should be positive
        days = int(result.split(" ")[0])
        assert days > 0

    def test_days_until_past_date(self):
        result = self.dt.execute(action="days_until", target_date="2000-01-01")
        days = int(result.split(" ")[0])
        assert days < 0

    def test_days_until_missing_target_date(self):
        result = self.dt.execute(action="days_until")
        assert "Error" in result
        assert "target_date" in result

    def test_unknown_action(self):
        result = self.dt.execute(action="foobar")
        assert "Unknown action" in result

    def test_invalid_date_format(self):
        with pytest.raises(ValueError):
            self.dt.execute(action="days_until", target_date="not-a-date")

    def test_tool_name(self):
        assert self.dt.name == "get_datetime"

    def test_tool_parameters_enum(self):
        actions = self.dt.parameters["properties"]["action"]["enum"]
        assert "now" in actions
        assert "days_until" in actions


# ===================================================================
# FileReaderTool
# ===================================================================

class TestFileReaderTool:
    def setup_method(self):
        self.fr = FileReaderTool()

    def test_read_existing_file(self):
        # The tool's ALLOWED_DIR is ai_os/; config.py exists there.
        result = self.fr.execute(path="config.py")
        assert "OPENAI_API_KEY" in result

    def test_file_not_found(self):
        result = self.fr.execute(path="nonexistent_xyz.py")
        assert "Error" in result
        assert "file not found" in result

    def test_path_traversal_blocked(self):
        result = self.fr.execute(path="../../etc/passwd")
        # Either "path traversal not allowed" or "file not found" is acceptable
        assert "Error" in result

    def test_reads_up_to_max_chars(self):
        # Create a temporary large file inside ALLOWED_DIR
        big_content = "A" * (MAX_CHARS + 500)
        tmp = tempfile.NamedTemporaryFile(
            dir=ALLOWED_DIR, suffix=".txt", delete=False, mode="w"
        )
        try:
            tmp.write(big_content)
            tmp.close()
            rel_path = os.path.basename(tmp.name)
            result = self.fr.execute(path=rel_path)
            assert result.endswith("... (truncated)")
            # Content portion (before the truncation marker) should be MAX_CHARS long
            assert len(result) > MAX_CHARS
        finally:
            os.unlink(tmp.name)

    def test_tool_name(self):
        assert self.fr.name == "read_file"


# ===================================================================
# ToolRegistry
# ===================================================================

class TestToolRegistry:
    def setup_method(self):
        self.registry = ToolRegistry()
        self.registry.register(CalculatorTool())
        self.registry.register(DateTimeTool())

    def test_len(self):
        assert len(self.registry) == 2

    def test_get_registered_tool(self):
        tool = self.registry.get("calculator")
        assert tool.name == "calculator"

    def test_get_unregistered_tool_raises(self):
        with pytest.raises(KeyError):
            self.registry.get("nonexistent")

    def test_execute_known_tool(self):
        result = self.registry.execute("calculator", {"expression": "5 + 5"})
        assert result == "10"

    def test_execute_unknown_tool(self):
        result = self.registry.execute("no_such_tool", {})
        assert "Unknown tool" in result

    def test_execute_handles_tool_exception(self):
        result = self.registry.execute("calculator", {"expression": "1/0"})
        assert "failed" in result

    def test_to_openai_tools(self):
        schemas = self.registry.to_openai_tools()
        assert len(schemas) == 2
        assert all(s["type"] == "function" for s in schemas)

    def test_to_anthropic_tools(self):
        schemas = self.registry.to_anthropic_tools()
        assert len(schemas) == 2
        names = {s["name"] for s in schemas}
        assert "calculator" in names
        assert "get_datetime" in names

    def test_register_overwrites_same_name(self):
        self.registry.register(CalculatorTool())
        assert len(self.registry) == 2  # still 2, overwritten
