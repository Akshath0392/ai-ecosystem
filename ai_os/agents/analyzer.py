import anthropic

from agents.base import BaseAgent
from schemas import AnalysisResult, PlanStep, ToolCall

client = anthropic.Anthropic()

MAX_TOOL_ROUNDS = 10


class AnalyzerAgent(BaseAgent):
    def run(self, step: PlanStep, context=None):
        self.logger.info(
            "Analyzing step %d: %s", step.step_number, step.description
        )

        def _call():
            memory_context = self.recall(step.description)

            prompt = f"Analyze deeply:\n{step.description}"
            if memory_context:
                prompt = f"{memory_context}\n\n{prompt}"

            messages = [{"role": "user", "content": prompt}]
            tools = (
                self.tool_registry.to_anthropic_tools()
                if self.tool_registry and len(self.tool_registry)
                else None
            )
            tool_calls_made = []

            for _ in range(MAX_TOOL_ROUNDS):
                kwargs = {
                    "model": "claude-3-opus-20240229",
                    "max_tokens": 2000,
                    "messages": messages,
                }
                if tools:
                    kwargs["tools"] = tools

                response = client.messages.create(**kwargs)

                if response.stop_reason != "tool_use":
                    break

                # Process tool use blocks
                messages.append({"role": "assistant", "content": response.content})
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        self.logger.info(
                            "Tool call: %s(%s)", block.name, block.input
                        )
                        result = self.tool_registry.execute(block.name, block.input)
                        tool_calls_made.append(
                            ToolCall(
                                tool_name=block.name,
                                arguments=block.input,
                                result=result,
                            )
                        )
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": result,
                            }
                        )
                messages.append({"role": "user", "content": tool_results})
            else:
                self.logger.warning("Hit max tool rounds (%d)", MAX_TOOL_ROUNDS)

            # Extract final text
            analysis_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    analysis_text += block.text

            self.logger.debug("Analysis result: %s", analysis_text[:200])

            return AnalysisResult(
                step=step,
                analysis=analysis_text,
                tool_calls=tool_calls_made,
            )

        return self._timed_run(_call)
