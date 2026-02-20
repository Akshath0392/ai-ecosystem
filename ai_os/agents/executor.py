from agents.base import BaseAgent
from schemas import AnalysisResult, ExecutionResult


class ExecutorAgent(BaseAgent):
    def run(self, analysis: AnalysisResult, context=None):
        self.logger.info(
            "Executing step %d: %s",
            analysis.step.step_number,
            analysis.step.description,
        )

        def _call():
            result = f"Executed: {analysis.step.description}"

            return ExecutionResult(
                step=analysis.step,
                analysis=analysis.analysis,
                result=result,
                tool_calls=analysis.tool_calls,
            )

        return self._timed_run(_call)
