from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from lib.sub_agent.state import SubAgentState
from lib.sub_agent.response_format import ExecTools, ExecToolValidity
from lib.prompt.prompt_loader import PromptLoader
from lib.util.message import create_user_message

class ExecToolCreator:
  def __init__(self, model, prompt_loader: PromptLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._checkpointer = InMemorySaver()
    self._answer_agent = create_agent(model=self._model,
                                      system_prompt=self._prompt_loader.get_system_prompt(),
                                      checkpointer=self._checkpointer,
                                      response_format=ProviderStrategy(schema=ExecTools,
                                                                       strict=True))
    self._reflection_agent = create_agent(model=self._model,
                                          system_prompt=self._prompt_loader.get_system_prompt(),
                                          checkpointer=self._checkpointer,
                                          response_format=ProviderStrategy(schema=ExecToolValidity,
                                                                           strict=True))

  def __call__(self, state: SubAgentState, config: RunnableConfig)->Command[Literal["execute_tool"]]:
    exec_plan = state.get_exec_plan()
    exec_tools = self._run(exec_plan=exec_plan)
    return Command(goto="execute_tool",
                   update={"exec_tools": exec_tools,
                           "total_tool_exec_step": exec_tools.count()})

  def _run(self, exec_plan: str)->ExecTools:
    while True:
      messages = [create_user_message(self._prompt_loader.get_user_prompt(mode="answer",
                                                                          exec_plan=exec_plan))]
      answer = self._answer_agent.invoke({"messages": messages},
                                         {"configurable": {"thread_id": "exec_tool_creator"}})
      messages = [create_user_message(self._prompt_loader.get_user_prompt(mode="reflection"))]
      reflection = self._reflection_agent.invoke({"messages": messages},
                                                 {"configurable": {"thread_id": "exec_tool_creator"}})
      exec_tool_validity = reflection["structured_response"]
      if exec_tool_validity.check_is_acceptable():
        exec_tools = answer["structured_response"]
        break
    return exec_tools