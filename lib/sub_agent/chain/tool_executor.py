from typing import Literal

from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from lib.sub_agent.state import SubAgentState
from lib.sub_agent.response_format import ToolResultValidity
from lib.prompt.prompt_loader import PromptLoader
from lib.tool.tool_loader import ToolLoader
from lib.util.message import create_system_message, create_user_message

class ToolExecutor:
  def __init__(self, model, prompt_loader: PromptLoader, tool_loader: ToolLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._tool_loader = tool_loader
    self._checkpointer = InMemorySaver()
    self._reflection_agent = create_agent(model=self._model,
                                          system_prompt=self._prompt_loader.get_system_prompt(),
                                          checkpointer=self._checkpointer,
                                          response_format=ProviderStrategy(schema=ToolResultValidity,
                                                                           strict=True))

  def __call__(self, state: SubAgentState, config: RunnableConfig)->Command[Literal["execute_tool", "create_works"]]:
    tool_call = state.get_tool_call()
    expected_return = state.get_expected_return()
    tool_result = self._run(tool_call=tool_call,
                            expected_return=expected_return)
    exec_tools = state.get_exec_tools()
    exec_tools[state.get_current_tool_exec_step()].result = tool_result
    total_tool_exec_step = state.get_total_tool_exec_step()
    next_tool_exec_step = state.get_current_tool_exec_step() + 1
    if next_tool_exec_step < total_tool_exec_step:
      return Command(goto="execute_tool",
                     update={"exec_tools": exec_tools,
                             "current_tool_exec_step": next_tool_exec_step})
    else:
      return Command(goto="create_works",
                     update={"exec_tools": exec_tools,
                             "current_tool_exec_step": next_tool_exec_step})

  def _run(self, tool_call: dict, expected_return: str)->dict:
    while True:
      tool_result = self._tool_loader.invoke(**tool_call)
      messages = [create_user_message(self._prompt_loader.get_user_prompt(mode="reflection",
                                                                          tool_call=tool_call,
                                                                          expected_return=expected_return,
                                                                          tool_result=tool_result,
                                                                          available_tools=self._tool_loader.get_available_tool_infos(["searcher", "ticker"])))]
      reflection = self._reflection_agent.invoke({"messages": messages},
                                                 {"configurable": {"thread_id": "tool_executor"}})
      tool_result_validity = reflection["structured_response"]
      if tool_result_validity.check_is_acceptable():
        break
      else:
        tool_call = tool_result_validity.get_modified_tool_call()
    return tool_result