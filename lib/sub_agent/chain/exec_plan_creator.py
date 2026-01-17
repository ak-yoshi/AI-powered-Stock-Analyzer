from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from lib.sub_agent.state import SubAgentState
from lib.sub_agent.response_format import ExecPlanValidity
from lib.prompt.prompt_loader import PromptLoader
from lib.tool.tool_loader import ToolLoader
from lib.util.message import create_user_message

class ExecPlanCreator:
  def __init__(self, model, prompt_loader: PromptLoader, tool_loader: ToolLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._tool_loader = tool_loader
    self._checkpointer = InMemorySaver()
    self._answer_agent = create_agent(model=self._model,
                                      system_prompt=self._prompt_loader.get_system_prompt(),
                                      checkpointer=self._checkpointer)
    self._reflection_agent = create_agent(model=self._model,
                                          system_prompt=self._prompt_loader.get_system_prompt(),
                                          checkpointer=self._checkpointer,
                                          response_format=ProviderStrategy(schema=ExecPlanValidity,
                                                                           strict=True))

  def __call__(self, state: SubAgentState, config: RunnableConfig)->Command[Literal["create_tools"]]:
    subtask_description = state.get_subtask_description()
    prerequisite_knowledge = state.get_prerequisite_knowledge()
    exec_plan = self._run(subtask_description=subtask_description,
                          prerequisite_knowledge=prerequisite_knowledge)
    return Command(goto="create_tools",
                   update={"exec_plan": exec_plan})

  def _run(self, subtask_description: str, prerequisite_knowledge: str)->str:
    while True:
      messages = [create_user_message(self._prompt_loader.get_user_prompt(mode="answer",
                                                                          subtask_description=subtask_description,
                                                                          prerequisite_knowledge=prerequisite_knowledge,
                                                                          available_tool_infos=self._tool_loader.get_available_tool_infos(["searcher", "ticker"])))]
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