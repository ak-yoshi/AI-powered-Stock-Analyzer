from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from lib.main_agent.state import MainAgentState
from lib.main_agent.response_format import ExecPlanValidity
from lib.prompt.prompt_loader import PromptLoader
from lib.util.message import create_system_message, create_user_message

class ExecPlanCreator:
  def __init__(self, model, prompt_loader: PromptLoader)->None:
    self._model = model
    self._checkpointer = InMemorySaver()
    self._answer_agent = create_agent(model=self._model,
                                      checkpointer=self._checkpointer)
    self._reflection_agent = create_agent(model=self._model,
                                          checkpointer=self._checkpointer,
                                          response_format=ProviderStrategy(schema=ExecPlanValidity,
                                                                           strict=True))
    self._prompt_loader = prompt_loader

  def __call__(self, state: MainAgentState, config: RunnableConfig)->Command[Literal["create_subtasks"]]:
    task = state.get_task()
    exec_plan = self._run(task=task)
    return Command(goto="create_subtasks",
                   update={"exec_plan": exec_plan})

  def _run(self, task: str)->str:
    while True:
      messages = [create_user_message(self._prompt_loader.get_user_prompt(mode="answer",
                                                                          task=task))]
      answer = self._answer_agent.invoke({"messages": messages},
                                         {"configurable": {"thread_id": "exec_plan_creator"}})
      messages = [create_user_message(self._prompt_loader.get_user_prompt(mode="reflection"))]
      reflection = self._reflection_agent.invoke({"messages": messages},
                                                 {"configurable": {"thread_id": "exec_plan_creator"}})
      exec_plan_validity = reflection["structured_response"]
      if exec_plan_validity.check_is_acceptable():
        exec_plan = answer["messages"][-1].content
        break
    return exec_plan