from json import dumps
from typing import Literal

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables.config import RunnableConfig
from langgraph.types import Command

from lib.sub_agent.state import SubAgentState
from lib.sub_agent.response_format import ToolResultValidity
from lib.prompt.prompt_loader import PromptLoader
from lib.tool.tool_loader import ToolLoader
from lib.util.message_manager import MessageManager

MAX_RETRY = 3

class AnswerCreator:
  def __init__(self, model, prompt_loader: PromptLoader, tool_loader: ToolLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._tool_loader = tool_loader
    self._callback = UsageMetadataCallbackHandler()
    self._tool_call_llm = self._model.bind_tools(self._tool_loader.get_tools(["visualizer"]))
    self._reflection_llm = self._model.with_structured_output(ToolResultValidity)
    self._answer_llm = model=self._model

  def __call__(self, state: SubAgentState, config: RunnableConfig|None = None)->Command[Literal["__end__"]]:
    subtask_description = state.get_subtask_description()
    work_results = state.get_work_results()
    subtask_answer, token_usage = self._run(subtask_description=subtask_description,
                                            work_results=work_results)
    return Command(goto="__end__",
                   update={"subtask_answer": subtask_answer,
                           "token_usages": [{"create_works": token_usage}]})

  def _run(self, subtask_description: str, work_results: list[str])->str:
    message_manager = MessageManager()
    message_manager.add_system_message(content=self._prompt_loader.get_system_prompt())
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="prerequisite",
                                                                                 subtask_description=subtask_description,
                                                                                 work_results=work_results))
    for _ in range(MAX_RETRY):
      message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="tool_call"))
      tool_calls = self._tool_call_llm.invoke(input=message_manager.get_messages()).tool_calls
      tool_results = []
      for tool_call in tool_calls:
        tool_result = self._tool_loader.invoke(**tool_call)
        message_manager.add_ai_message(content=dumps(tool_call))
        message_manager.add_ai_message(content=dumps(tool_result))
        tool_results.append(tool_result)
      message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="reflection",
                                                                                   tool_results=tool_results,
                                                                                   available_tools=self._tool_loader.get_available_tool_infos(["visualizer"])))
      reflection = self._reflection_llm.invoke(input=message_manager.get_messages(),
                                               config={"callbacks": [self._callback]})
      message_manager.add_ai_message(content=reflection.model_dump_json(),
                                     callback=self._callback)
      tool_result_validity = reflection
      if tool_result_validity.check_is_acceptable():
        break
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="answer",
                                                                                 tool_results=tool_results))
    answer = self._answer_llm.invoke(input=message_manager.get_messages(),
                                     config={"callbacks": [self._callback]})
    message_manager.add_ai_message(content=answer.content,
                                   callback=self._callback)
    subtask_answer = answer.content
    return subtask_answer, message_manager.get_token_usage()


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  model = get_llm_model(target="openai")
  prompt_loader = PromptLoader("prompt/sub_agent")
  tool_loader = ToolLoader()
  chain = AnswerCreator(model=model,
                        prompt_loader=prompt_loader,
                        tool_loader=tool_loader)
  result = chain(SubAgentState(subtask_description="Explain the stock chart pattern of AAPL based on the moving average lines.",
                               basic_knowledge="1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                                2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                                3. If RSI is above 70, the stock is considered overbought; below 30, oversold.",
                               work_results=["Over the past month, the close price history of AAPL shows a downward trend.\
                                              The 5-day moving average (MA5) has decreased from 272.66 on December 22, 2025, to 259.00 on January 16, 2026.\
                                              This indicates a consistent decline in the short-term price movements.\
                                              Similarly, the 25-day moving average (MA25) also reflects a downward trend, starting at 275.64 on December 22, 2025, and dropping to 268.25 by January 16, 2026.\
                                              This further confirms the overall bearish sentiment in the stock's performance over the last month.\
                                              In summary, both the short-term and long-term moving averages indicate that AAPL has experienced a significant decline in its closing prices, suggesting a bearish trend in the stock's performance during this period.",
                                             "To determine if a bullish signal is present based on the crossover pattern of the 5-day moving average (MA5) and the 25-day moving average (MA25), we can analyze the most recent values of both moving averages.\
                                              As of January 16, 2026:\
                                              - The 5-day moving average (MA5) is 259.\
                                              - The 25-day moving average (MA25) is 268.25.\
                                              Since the MA5 (259) is below the MA25 (268.25), there is currently no bullish signal present, as a bullish crossover would require the MA5 to cross above the MA25.\
                                              Therefore, the analysis indicates that the market is not showing a bullish trend at this time."]))
  print(result)