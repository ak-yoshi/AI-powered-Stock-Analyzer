from typing import Literal

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables.config import RunnableConfig
from langgraph.types import Command

from lib.sub_agent.state import SubAgentState
from lib.sub_agent.response_format import ExecPlanValidity
from lib.prompt.prompt_loader import PromptLoader
from lib.tool.tool_loader import ToolLoader
from lib.util.message_manager import MessageManager

MAX_RETRY = 3

class ExecPlanCreator:
  def __init__(self, model, prompt_loader: PromptLoader, tool_loader: ToolLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._tool_loader = tool_loader
    self._callback = UsageMetadataCallbackHandler()
    self._answer_llm = self._model
    self._reflection_llm = self._model.with_structured_output(ExecPlanValidity)

  def __call__(self, state: SubAgentState, config: RunnableConfig|None = None)->Command[Literal["create_tools"]]:
    subtask_description = state.get_subtask_description()
    prerequisite_knowledge = state.get_prerequisite_knowledge()
    exec_plan, token_usage = self._run(subtask_description=subtask_description,
                                       prerequisite_knowledge=prerequisite_knowledge)
    return Command(goto="create_tools",
                   update={"exec_plan": exec_plan,
                           "token_usages": [{"create_plan": token_usage}]})

  def _run(self, subtask_description: str, prerequisite_knowledge: str)->str:
    message_manager = MessageManager()
    message_manager.add_system_message(content=self._prompt_loader.get_system_prompt())
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="prerequisite",
                                                                                 subtask_description=subtask_description,
                                                                                 prerequisite_knowledge=prerequisite_knowledge,
                                                                                 available_tool_infos=self._tool_loader.get_available_tool_infos(["searcher", "ticker"])))
    for _ in range(MAX_RETRY):
      message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="answer"))
      answer = self._answer_llm.invoke(input=message_manager.get_messages(),
                                       config={"callbacks": [self._callback]})
      message_manager.add_ai_message(content=answer.content,
                                     callback=self._callback)
      message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="reflection"))
      reflection = self._reflection_llm.invoke(input=message_manager.get_messages(),
                                               config={"callbacks": [self._callback]})
      message_manager.add_ai_message(content=reflection.model_dump_json(),
                                     callback=self._callback)
      exec_plan = answer.content
      exec_plan_validity = reflection
      if exec_plan_validity.check_is_acceptable():
        break
    return exec_plan, message_manager.get_token_usage()


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  model = get_llm_model(target="openai")
  prompt_loader = PromptLoader("prompt/sub_agent")
  tool_loader = ToolLoader()
  chain = ExecPlanCreator(model=model,
                          prompt_loader=prompt_loader,
                          tool_loader=tool_loader)
  result = chain(SubAgentState(subtask_description="Explain the stock chart pattern of AAPL based on the moving average lines.",
                                basic_knowledge="The following knowledges are useful for stock chart analysis.\
                                                 1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                                 2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                                 3. If RSI is above 70, the stock is considered overbought; below 30, oversold.",
                               prerequisite_knowledge="To analyze the stock chart pattern of AAPL based on moving averages, the following information is relevant.\
                                                       If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal."))
  print(result)