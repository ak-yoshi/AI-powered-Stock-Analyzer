from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from lib.main_agent.state import MainAgentState
from lib.main_agent.response_format import Subtasks, SubtasksValidity
from lib.prompt.prompt_loader import PromptLoader
from lib.util.message import create_system_message, create_user_message

class SubtaskCreator:
  def __init__(self, model, prompt_loader: PromptLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._checkpointer = InMemorySaver()
    self._answer_agent = create_agent(model=self._model,
                                      checkpointer=self._checkpointer,
                                      response_format=ProviderStrategy(schema=Subtasks,
                                                                       strict=True))
    self._reflection_agent = create_agent(model=self._model,
                                          checkpointer=self._checkpointer,
                                          response_format=ProviderStrategy(schema=SubtasksValidity,
                                                                           strict=True))

  def __call__(self, state: MainAgentState, config: RunnableConfig)->Command[Literal["execute_subtask"]]:
    exec_plan = state.get_exec_plan()
    subtasks = self._run(exec_plan=exec_plan)
    return Command(goto="execute_subtask",
                   update={"subtasks": subtasks,
                           "total_subtask_exec_step": subtasks.count()})

  def _run(self, exec_plan: str)->str:
    while True:
      messages = [create_user_message(self._prompt_loader.get_user_prompt(mode="answer",
                                                                          exec_plan=exec_plan))]
      answer = self._answer_agent.invoke({"messages": messages},
                                         {"configurable": {"thread_id": "subtask_creator"}})
      messages = [create_user_message(self._prompt_loader.get_user_prompt(mode="reflection"))]
      reflection = self._reflection_agent.invoke({"messages": messages},
                                                 {"configurable": {"thread_id": "subtask_creator"}})
      subtasks_validity = reflection["structured_response"]
      if subtasks_validity.check_is_acceptable():
        subtasks = answer["structured_response"]
        break
    return subtasks