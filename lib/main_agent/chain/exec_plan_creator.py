from typing import Literal

from langchain_core.runnables.config import RunnableConfig
from langgraph.types import Command

from lib.main_agent.state import MainAgentState
from lib.main_agent.response_format import ExecPlanValidity
from lib.prompt.prompt_loader import PromptLoader
from lib.util.message_manager import MessageManager

MAX_RETRY = 3

class ExecPlanCreator:
  def __init__(self, model, prompt_loader: PromptLoader)->None:
    self._model = model
    self._answer_agent = self._model
    self._prompt_loader = prompt_loader
    self._reflection_agent = self._model.with_structured_output(ExecPlanValidity)

  def __call__(self, state: MainAgentState, config: RunnableConfig|None = None)->Command[Literal["create_subtasks"]]:
    task = state.get_task()
    exec_plan = self._run(task=task)
    return Command(goto="create_subtasks",
                   update={"exec_plan": exec_plan})

  def _run(self, task: str)->str:
    message_manager = MessageManager()
    message_manager.add_system_message(self._prompt_loader.get_system_prompt())
    message_manager.add_user_message(self._prompt_loader.get_user_prompt(mode="prerequisite",
                                                                         task=task))
    for _ in range(MAX_RETRY):
      message_manager.add_user_message(self._prompt_loader.get_user_prompt(mode="answer"))
      answer = self._answer_agent.invoke(message_manager.get_messages())
      message_manager.add_ai_message(answer.content)
      message_manager.add_user_message(self._prompt_loader.get_user_prompt(mode="reflection"))
      reflection = self._reflection_agent.invoke(message_manager.get_messages())
      message_manager.add_ai_message(reflection.model_dump_json())
      exec_plan = answer.content
      exec_plan_validity = reflection
      if exec_plan_validity.check_is_acceptable():
        break
    return exec_plan


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  model = get_llm_model(target="openai")
  prompt_loader = PromptLoader("prompt/main_agent")
  chain = ExecPlanCreator(model=model,
                          prompt_loader=prompt_loader)
  result = chain(MainAgentState(task="Explain the stock chart pattern of AAPL based on the moving averages, MACD, and RSI indicators.",
                                basic_knowledge="The following knowledges are useful for stock chart analysis.\
                                                 1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                                 2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                                 3. If RSI is above 70, the stock is considered overbought; below 30, oversold."))
  print(result)