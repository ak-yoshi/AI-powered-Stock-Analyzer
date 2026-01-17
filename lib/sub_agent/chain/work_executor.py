from typing import Literal

from langchain.agents import create_agent
from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from lib.sub_agent.state import SubAgentState
from lib.prompt.prompt_loader import PromptLoader
from lib.tool.tool_loader import ToolLoader
from lib.util.message import create_system_message, create_user_message
from lib.util.middleware import handle_tool_errors

class WorkExecutor:
  def __init__(self, model, prompt_loader: PromptLoader, tool_loader: ToolLoader)->None:
    self._model = model
    self._checkpointer = InMemorySaver()
    self._answer_agent = create_agent(model=self._model,
                                      tools=tool_loader.get_tools(["visualizer"]),
                                      middleware=[handle_tool_errors],
                                      checkpointer=self._checkpointer)
    self._prompt_loader = prompt_loader

  def __call__(self, state: SubAgentState, config: RunnableConfig)->Command[Literal["execute_work", "__end__"]]:
    prerequisite_knowledge = state.get_prerequisite_knowledge()
    work_description = state.get_work_description()
    tool_results = state.get_tool_results()
    work_result = self._run(prerequisite_knowledge=prerequisite_knowledge,
                            work_description=work_description,
                            tool_results=tool_results)
    exec_works = state.get_exec_works()
    exec_works[state.get_current_work_exec_step()].result = work_result
    total_work_exec_step = state.get_total_work_exec_step()
    next_work_exec_step = state.get_current_work_exec_step() + 1
    if next_work_exec_step < total_work_exec_step:
      return Command(goto="execute_work",
                     update={"exec_works": exec_works,
                             "current_work_exec_step": next_work_exec_step})
    else:
      return Command(goto="__end__",
                     update={"exec_works": exec_works,
                             "current_work_exec_step": next_work_exec_step,
                             "subtask_answer": exec_works.get_work_results()})

  def _run(self, prerequisite_knowledge: str, work_description: str, tool_results: dict)->dict:
    messages = [create_user_message(self._prompt_loader.get_user_prompt(mode="answer",
                                                                        prerequisite_knowledge=prerequisite_knowledge,
                                                                        work_description=work_description,
                                                                        tool_results=tool_results))]
    answer = self._answer_agent.invoke({"messages": messages},
                                       {"configurable": {"thread_id": "work_executor"}})
    return answer["messages"][-1].content