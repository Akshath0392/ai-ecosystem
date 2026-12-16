import json

from openai import OpenAI

from agents.base import BaseAgent
from schemas import PlannerOutput, PlanStep, ToolCall

client = OpenAI()

MAX_TOOL_ROUNDS = 10


class PlannerAgent(BaseAgent):
    def run(self, problem, context=None):
        self.logger.info("Planning for: %s", problem)

        def _call():
            memory_context = self.recall(problem)

            memory_section = (
                "[Memory Context]\n{}\n".format(memory_context)
                if memory_context
                else ""
            )
            prompt = (
                "Break this problem into executable steps.\n"
                "Return a JSON list of objects with \"step_number\" and \"description\".\n"
                "Use the provided tools if they help you create a better plan.\n\n"
                f"{memory_section}"
                f"Problem:\n{problem}"
            )

            messages = [{"role": "user", "content": prompt}]
            tools = (
                self.tool_registry.to_openai_tools()
                if self.tool_registry and len(self.tool_registry)
                else None
            )
            tool_calls_made = []

            for _ in range(MAX_TOOL_ROUNDS):
                kwargs = {"model": "gpt-4.1", "messages": messages}
                if tools:
                    kwargs["tools"] = tools

                response = client.chat.completions.create(**kwargs)
                message = response.choices[0].message

                if not message.tool_calls:
                    break

                # Process tool calls
                messages.append(message)
                for tc in message.tool_calls:
                    args = json.loads(tc.function.arguments)
                    self.logger.info(
                        "Tool call: %s(%s)", tc.function.name, args
                    )
                    result = self.tool_registry.execute(tc.function.name, args)
                    tool_calls_made.append(
                        ToolCall(
                            tool_name=tc.function.name,
                            arguments=args,
                            result=result,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result,
                        }
                    )
            else:
                self.logger.warning("Hit max tool rounds (%d)", MAX_TOOL_ROUNDS)

            raw = message.content
            self.logger.debug("Raw planner response: %s", raw)

            parsed = json.loads(raw)
            steps = [PlanStep(**s) for s in parsed]
            output = PlannerOutput(problem=problem, steps=steps)

            self.logger.info(
                "Generated %d steps (used %d tool calls)",
                len(output.steps),
                len(tool_calls_made),
            )
            return output

        return self._timed_run(_call)
