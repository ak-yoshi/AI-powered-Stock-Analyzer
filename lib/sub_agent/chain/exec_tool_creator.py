from typing import Literal

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables.config import RunnableConfig
from langgraph.types import Command

from lib.sub_agent.state import SubAgentState
from lib.sub_agent.response_format import ExecTools, ExecToolValidity
from lib.prompt.prompt_loader import PromptLoader
from lib.util.message_manager import MessageManager

MAX_RETRY = 3

class ExecToolCreator:
  def __init__(self, model, prompt_loader: PromptLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._callback = UsageMetadataCallbackHandler()
    self._answer_llm = self._model.with_structured_output(ExecTools)
    self._reflection_llm = self._model.with_structured_output(ExecToolValidity)

  def __call__(self, state: SubAgentState, config: RunnableConfig|None = None)->Command[Literal["execute_tool"]]:
    exec_plan = state.get_exec_plan()
    exec_tools, token_usage = self._run(exec_plan=exec_plan)
    return Command(goto="execute_tool",
                   update={"exec_tools": exec_tools,
                           "total_tool_exec_step": exec_tools.count(),
                           "token_usages": [{"create_tools": token_usage}]})

  def _run(self, exec_plan: str)->ExecTools:
    message_manager = MessageManager()
    message_manager.add_system_message(content=self._prompt_loader.get_system_prompt())
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="prerequisite",
                                                                                 exec_plan=exec_plan))
    for _ in range(MAX_RETRY):
      message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="answer"))
      answer = self._answer_llm.invoke(input=message_manager.get_messages(),
                                       config={"callbacks": [self._callback]})
      message_manager.add_ai_message(content=answer.model_dump_json(),
                                     callback=self._callback)
      message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="reflection"))
      reflection = self._reflection_llm.invoke(input=message_manager.get_messages(),
                                               config={"callbacks": [self._callback]})
      message_manager.add_ai_message(content=reflection.model_dump_json(),
                                     callback=self._callback)
      exec_tools = answer
      exec_tool_validity = reflection
      if exec_tool_validity.check_is_acceptable():
        break
    return exec_tools, message_manager.get_token_usage()


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  model = get_llm_model(target="openai")
  prompt_loader = PromptLoader("prompt/sub_agent")
  chain = ExecToolCreator(model=model,
                          prompt_loader=prompt_loader)
  result = chain(SubAgentState(subtask_description="Explain the stock chart pattern of AAPL based on the moving average lines.",
                                basic_knowledge="The following knowledges are useful for stock chart analysis.\
                                                 1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                                 2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                                 3. If RSI is above 70, the stock is considered overbought; below 30, oversold.",
                               prerequisite_knowledge="To analyze the stock chart pattern of AAPL based on moving averages, the following information is relevant.\
                                                       If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.",
                               exec_plan="Execution Tool List:\
                                          #TOOL0:\
                                          - Name: get_close_price_history\
                                          - Args:\
                                            - ticker: \"AAPL\"\
                                            - period: \"1mo\"\
                                            - interval: \"1d\"\
                                          - Expected Return:\
                                            - List of date & close price for AAPL over the last month.\
                                          #TOOL1:\
                                          - Name: get_mean_average_price\
                                          - Args:\
                                            - ticker: \"AAPL\"\
                                            - period: \"1mo\"\
                                            - window_size: 5\
                                            - interval: \"1d\"\
                                          - Expected Return: List of date & 5-day mean average price for AAPL over the last month.\
                                          #TOOL2:\
                                          - Name: get_mean_average_price\
                                          - Args:\
                                            - ticker: \"AAPL\"\
                                            - period: \"1mo\"\
                                            - window_size: 25\
                                            - interval: \"1d\"\
                                          - Expected Return: List of date & 5-day mean average price for AAPL over the last month.\
                                          Execution Work List:\
                                          #WORK0:\
                                          - Description: Analyze the close price history of AAPL to identify the current trend and price movements over the last month.\
                                          #WORK1:\
                                          - Description: Compare the 5-day moving average with the 25-day moving average to determine if a bullish signal is present based on the crossover pattern.\n"))
  print(result)