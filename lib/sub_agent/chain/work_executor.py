from typing import Literal

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables.config import RunnableConfig
from langgraph.types import Command

from lib.sub_agent.state import SubAgentState
from lib.prompt.prompt_loader import PromptLoader
from lib.util.message_manager import MessageManager

class WorkExecutor:
  def __init__(self, model, prompt_loader: PromptLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._callback = UsageMetadataCallbackHandler()
    self._answer_llm = self._model

  def __call__(self, state: SubAgentState, config: RunnableConfig|None = None)->Command[Literal["execute_work", "create_answer"]]:
    prerequisite_knowledge = state.get_prerequisite_knowledge()
    work_description = state.get_work_description()
    tool_results = state.get_tool_results()
    work_result, token_usage = self._run(prerequisite_knowledge=prerequisite_knowledge,
                                         work_description=work_description,
                                         tool_results=tool_results)
    total_work_exec_step = state.get_total_work_exec_step()
    next_work_exec_step = state.get_current_work_exec_step() + 1
    if next_work_exec_step < total_work_exec_step:
      return Command(goto="execute_work",
                     update={"work_results": [work_result],
                             "current_work_exec_step": next_work_exec_step,
                             "token_usages": [{"execute_tool": token_usage}]})
    else:
      return Command(goto="create_answer",
                     update={"work_results": [work_result],
                             "current_work_exec_step": next_work_exec_step,
                             "token_usages": [{"execute_tool": token_usage}]})

  def _run(self, prerequisite_knowledge: str, work_description: str, tool_results: dict)->dict:
    message_manager = MessageManager()
    message_manager.add_system_message(content=self._prompt_loader.get_system_prompt())
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="prerequisite",
                                                                                 prerequisite_knowledge=prerequisite_knowledge,
                                                                                 work_description=work_description,
                                                                                 tool_results=tool_results))
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="answer"))
    answer = self._answer_llm.invoke(input=message_manager.get_messages(),
                                     config={"callbacks": [self._callback]})
    message_manager.add_ai_message(content=answer.content,
                                   callback=self._callback)
    work_result = answer.content
    return work_result, message_manager.get_token_usage()


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  from lib.sub_agent.response_format import ExecWorks, ExecWork
  model = get_llm_model(target="openai")
  prompt_loader = PromptLoader("prompt/sub_agent")
  chain = WorkExecutor(model=model,
                       prompt_loader=prompt_loader)
  result = chain(SubAgentState(subtask_description="Explain the stock chart pattern of AAPL based on the moving average lines.",
                               basic_knowledge="1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                                2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                                3. If RSI is above 70, the stock is considered overbought; below 30, oversold.",
                               exec_works=ExecWorks(contents=[ExecWork(description="Analyze the close price history of AAPL to identify the current trend and price movements over the last month."),
                                                              ExecWork(description="Compare the 5-day moving average with the 25-day moving average to determine if a bullish signal is present based on the crossover pattern.")]),
                               tool_results=[{'history': {'2025-12-22': {'MA5': '272.66'}, '2025-12-23': {'MA5': '272.21'}, '2025-12-24': {'MA5': '272.6'}, '2025-12-26': {'MA5': '272.84'}, '2025-12-29': {'MA5': '272.86'}, '2025-12-30': {'MA5': '273.28'},
                                                          '2025-12-31': {'MA5': '273.18'}, '2026-01-02': {'MA5': '272.62'}, '2026-01-05': {'MA5': '271.39'}, '2026-01-06': {'MA5': '269.11'}, '2026-01-07': {'MA5': '266.56'}, '2026-01-08': {'MA5': '264'},
                                                          '2026-01-09': {'MA5': '261.67'}, '2026-01-12': {'MA5': '260.27'}, '2026-01-13': {'MA5': '260.01'}, '2026-01-14': {'MA5': '259.93'}, '2026-01-15': {'MA5': '259.77'}, '2026-01-16': {'MA5': '259'}}},
                                             {'history': {'2025-12-22': {'MA25': '275.64'}, '2025-12-23': {'MA25': '275.83'}, '2025-12-24': {'MA25': '276.09'}, '2025-12-26': {'MA25': '276.28'}, '2025-12-29': {'MA25': '276.58'}, '2025-12-30': {'MA25': '276.65'},
                                                          '2025-12-31': {'MA25': '276.48'}, '2026-01-02': {'MA25': '276.25'}, '2026-01-05': {'MA25': '275.83'}, '2026-01-06': {'MA25': '275.17'}, '2026-01-07': {'MA25': '274.26'}, '2026-01-08': {'MA25': '273.18'},
                                                          '2026-01-09': {'MA25': '272.19'}, '2026-01-12': {'MA25': '271.37'}, '2026-01-13': {'MA25': '270.66'}, '2026-01-14': {'MA25': '269.94'}, '2026-01-15': {'MA25': '269.18'}, '2026-01-16': {'MA25': '268.25'}}}],
                               total_work_exec_step=2))
  print(result)