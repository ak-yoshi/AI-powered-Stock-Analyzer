from typing import Literal

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables.config import RunnableConfig
from langgraph.types import Command

from lib.main_agent.state import MainAgentState
from lib.prompt.prompt_loader import PromptLoader
from lib.tool.tool_loader import ToolLoader
from lib.util.message_manager import MessageManager

class AnswerCreator:
  def __init__(self, model, prompt_loader: PromptLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._callback = UsageMetadataCallbackHandler()
    self._answer_llm = self._model

  def __call__(self, state: MainAgentState, config: RunnableConfig|None = None)->Command[Literal["__end__"]]:
    task = state.get_task()
    subtask_answers = state.get_subtask_answers()
    final_answer, token_usage = self._run(task=task,
                                          subtask_answers=subtask_answers)
    return Command(goto="__end__",
                   update={"final_answer": final_answer,
                           "token_usages": [{"create_answer": token_usage}]})

  def _run(self, task: str, subtask_answers: list[str])->str:
    message_manager = MessageManager()
    message_manager.add_system_message(content=self._prompt_loader.get_system_prompt())
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="prerequisite",
                                                                                 task=task,
                                                                                 subtask_answers=subtask_answers))
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="answer"))
    answer = self._answer_llm.invoke(input=message_manager.get_messages(),
                                     config={"callbacks": [self._callback]})
    message_manager.add_ai_message(content=answer.content,
                                   callback=self._callback)
    final_answer = answer.content
    return final_answer, message_manager.get_token_usage()


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  model = get_llm_model(target="openai")
  prompt_loader = PromptLoader("prompt/main_agent")
  chain = AnswerCreator(model=model,
                        prompt_loader=prompt_loader)
  result = chain(MainAgentState(task="Explain the stock chart pattern of AAPL based on the moving averages, MACD, and RSI indicators.",
                                basic_knowledge="The following knowledges are useful for stock chart analysis.\
                                                 1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                                 2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                                 3. If RSI is above 70, the stock is considered overbought; below 30, oversold.",
                                subtask_answers=["The MA5 has fallen below the MA25, indicating that a dead cross has occurred.",
                                                 "The MACD has fallen below the signal line, indicating that a dead cross has occurred.",
                                                 "The RSI has fallen below 30, indicating that a oversold condition has occurred."]))
  print(result)
