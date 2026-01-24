from typing import Literal

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables.config import RunnableConfig
from langgraph.types import Command

from lib.sub_agent.state import SubAgentState
from lib.prompt.prompt_loader import PromptLoader
from lib.util.message_manager import MessageManager

class KnowledgeExtractor:
  def __init__(self, model, prompt_loader: PromptLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._callback = UsageMetadataCallbackHandler()
    self._answer_llm = self._model

  def __call__(self, state: SubAgentState, config: RunnableConfig|None = None)->Command[Literal["create_plan"]]:
    subtask_description = state.get_subtask_description()
    basic_knowledge = state.get_basic_knowledge()
    prerequisite_knowledge, token_usage = self._run(subtask_description=subtask_description,
                                                    basic_knowledge=basic_knowledge)
    return Command(goto="create_plan",
                   update={"prerequisite_knowledge": prerequisite_knowledge,
                           "token_usages": [{"extract_knowledge": token_usage}]})

  def _run(self, subtask_description: str, basic_knowledge: str)->str:
    message_manager = MessageManager()
    message_manager.add_system_message(content=self._prompt_loader.get_system_prompt())
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="prerequisite",
                                                                                 subtask_description=subtask_description,
                                                                                 basic_knowledge=basic_knowledge))
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="answer"))
    answer = self._answer_llm.invoke(input=message_manager.get_messages(),
                                     config={"callbacks": [self._callback]})
    message_manager.add_ai_message(content=answer.content,
                                   callback=self._callback)
    prerequisite_knowledge = answer.content
    return prerequisite_knowledge, message_manager.get_token_usage()


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  model = get_llm_model(target="openai")
  prompt_loader = PromptLoader("prompt/sub_agent")
  chain = KnowledgeExtractor(model=model,
                             prompt_loader=prompt_loader)
  result = chain(SubAgentState(subtask_description="Explain the stock chart pattern of AAPL based on the moving average lines.",
                                basic_knowledge="The following knowledges are useful for stock chart analysis.\
                                                 1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                                 2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                                 3. If RSI is above 70, the stock is considered overbought; below 30, oversold."))
  print(result)