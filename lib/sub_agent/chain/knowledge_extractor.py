from typing import Literal

from langchain.agents import create_agent
from langgraph.types import Command
from langchain_core.runnables.config import RunnableConfig

from lib.sub_agent.state import SubAgentState
from lib.prompt.prompt_loader import PromptLoader
from lib.util.message import create_user_message

class KnowledgeExtractor:
  def __init__(self, model, prompt_loader: PromptLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._answer_agent = create_agent(model=self._model,
                                      system_prompt=self._prompt_loader.get_system_prompt())

  def __call__(self, state: SubAgentState, config: RunnableConfig)->Command[Literal["create_plan"]]:
    subtask_description = state.get_subtask_description()
    basic_knowledge = state.get_basic_knowledge()
    prerequisite_knowledge = self._run(subtask_description=subtask_description,
                                       basic_knowledge=basic_knowledge)
    return Command(goto="create_plan",
                   update={"prerequisite_knowledge": prerequisite_knowledge})

  def _run(self, subtask_description: str, basic_knowledge: str)->str:
    messages = [create_user_message(self._prompt_loader.get_user_prompt(mode="answer",
                                                                        subtask_description=subtask_description,
                                                                        basic_knowledge=basic_knowledge))]
    response = self._answer_agent.invoke({"messages": messages})
    prerequisite_knowledge = response["messages"][-1].content
    return prerequisite_knowledge