from json import dumps
from typing import Literal

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables.config import RunnableConfig
from langgraph.types import Command

from lib.sub_agent.state import SubAgentState
from lib.sub_agent.response_format import ToolResultValidity
from lib.prompt.prompt_loader import PromptLoader
from lib.tool.tool_loader import ToolLoader
from lib.util.util import recursive_merge
from lib.util.message_manager import MessageManager

MAX_RETRY = 3

class ToolExecutor:
  def __init__(self, model, prompt_loader: PromptLoader, tool_loader: ToolLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._tool_loader = tool_loader
    self._callback = UsageMetadataCallbackHandler()
    self._tool_call_llm = self._model.bind_tools(self._tool_loader.get_tools(["searcher", "ticker"]))
    self._reflection_llm = self._model.with_structured_output(ToolResultValidity)

  def __call__(self, state: SubAgentState, config: RunnableConfig|None = None)->Command[Literal["execute_tool", "create_works"]]:
    tool_description = state.get_tool_description()
    expected_return = state.get_expected_return()
    tool_result, token_usage = self._run(tool_description=tool_description,
                                         expected_return=expected_return)
    total_tool_exec_step = state.get_total_tool_exec_step()
    next_tool_exec_step = state.get_current_tool_exec_step() + 1
    if next_tool_exec_step < total_tool_exec_step:
      return Command(goto="execute_tool",
                     update={"tool_results": [tool_result],
                             "current_tool_exec_step": next_tool_exec_step,
                             "token_usages": [{"execute_tool": token_usage}]})
    else:
      return Command(goto="create_works",
                     update={"tool_results": [tool_result],
                             "current_tool_exec_step": next_tool_exec_step,
                             "token_usages": [{"execute_tool": token_usage}]})

  def _run(self, tool_description: str, expected_return: str)->dict:
    message_manager = MessageManager()
    message_manager.add_system_message(content=self._prompt_loader.get_system_prompt())
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="prerequisite",
                                                                                 tool_description=tool_description,
                                                                                 expected_return=expected_return))
    for _ in range(MAX_RETRY):
      tool_calls = self._tool_call_llm.invoke(input=message_manager.get_messages()).tool_calls
      tool_results = []
      for tool_call in tool_calls:
        tool_result = self._tool_loader.invoke(**tool_call)
        message_manager.add_ai_message(content=dumps(tool_call))
        message_manager.add_ai_message(content=dumps(tool_result))
        tool_results.append(tool_result)
      message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="reflection",
                                                                                   tool_results=tool_results,
                                                                                   available_tools=self._tool_loader.get_available_tool_infos(["searcher", "ticker"])))
      reflection = self._reflection_llm.invoke(input=message_manager.get_messages(),
                                               config={"callbacks": [self._callback]})
      message_manager.add_ai_message(content=reflection.model_dump_json(),
                                     callback=self._callback)
      tool_result_validity = reflection
      if tool_result_validity.check_is_acceptable():
        break
    return recursive_merge(*tool_results), message_manager.get_token_usage()


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  from lib.sub_agent.response_format import ExecTools, ExecTool
  model = get_llm_model(target="openai")
  prompt_loader = PromptLoader("prompt/sub_agent")
  tool_loader = ToolLoader()
  chain = ToolExecutor(model=model,
                       prompt_loader=prompt_loader,
                       tool_loader=tool_loader)
  result = chain(SubAgentState(subtask_description="Explain the stock chart pattern of AAPL based on the moving average lines.",\
                               basic_knowledge="1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                                2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                                3. If RSI is above 70, the stock is considered overbought; below 30, oversold.",\
                               exec_tools=ExecTools(contents=[ExecTool(description="get_close_price_history with args: ticker: 'AAPL', period: '1mo', interval: '1d'",\
                                                                       expected_return='List of date & open price for AAPL over the last month.'),\
                                                              ExecTool(description="get_mean_average_price with args: ticker: 'AAPL', period: '1mo', window_size: 5, interval: '1d'",\
                                                                       expected_return='List of date & 5-day mean average price for AAPL over the last month.'),\
                                                              ExecTool(description="get_mean_average_price with args: ticker: 'AAPL', period: '1mo', window_size: 25, interval: '1d'",\
                                                                       expected_return='List of date & 25-day mean average price for AAPL over the last month.')]),\
                               total_tool_exec_step=3))
  print(result)