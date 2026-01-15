from typing import Literal

from langgraph.types import Command
from langchain_core.runnables.config import RunnableConfig

from lib.main_agent.state import MainAgentState
from lib.main_agent.response_format import Subtasks

class SubtaskExecutor:
  def __init__(self, model)->None:
    self._model = model

  def __call__(self, state: MainAgentState, config: RunnableConfig)->Command[Literal["execute_subtask", "__end__"]]:
    subtask_description = state.get_subtask_description()
    basic_knowledge = state.get_basic_knowledge()
    subtask_answer = self._run(subtask_description=subtask_description,
                               basic_knowledge=basic_knowledge)
    total_subtask_exec_step = state.get_total_subtask_exec_step()
    next_subtask_exec_step = state.get_current_subtask_exec_step() + 1
    subtasks = self._get_updated_subtasks(state, subtask_answer)
    if next_subtask_exec_step < total_subtask_exec_step:
      return Command(goto="execute_subtask",
                     update={"subtasks": subtasks,
                             "current_subtask_exec_step": next_subtask_exec_step})
    else:
      return Command(goto="__end__",
                     update={"subtasks": subtasks,
                             "current_subtask_exec_step": next_subtask_exec_step,
                             "final_answer": subtasks})

  def _run(self, subtask_description: str, basic_knowledge: str)->str:
    return subtask_description

  def _get_updated_subtasks(self, state: MainAgentState, subtask_answer: str)->Subtasks:
    current_subtask_exec_step = state.get_current_subtask_exec_step()
    subtasks = state.get_subtasks()
    subtasks[current_subtask_exec_step].answer = subtask_answer
    return subtasks