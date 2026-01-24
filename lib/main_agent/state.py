from __future__ import annotations

from operator import add
from pydantic import BaseModel
from typing import Optional, Sequence, Annotated

from lib.main_agent.response_format import Subtasks

class MainAgentInputState(BaseModel):
  task: str
  basic_knowledge: str

class MainAgentPrivateState(BaseModel):
  exec_plan: Optional[str] = None
  subtasks: Optional[Subtasks] = None
  subtask_answers: Annotated[Sequence[Optional[str]], add] = []
  total_subtask_exec_step: int = 0
  current_subtask_exec_step: int = 0

class MainAgentOutputState(BaseModel):
  final_answer: Optional[str] = None
  token_usages: Annotated[Sequence[Optional[dict]], add] = []

class MainAgentState(MainAgentInputState, MainAgentPrivateState, MainAgentOutputState):
  def get_task(self)->str:
    return self.task

  def get_basic_knowledge(self)->str:
    return self.basic_knowledge

  def get_exec_plan(self)->str:
    return self.exec_plan

  def get_subtask_description(self)->str:
    if self.subtasks is None:
      raise ValueError("Subtasks have not been created yet.")
    if self.current_subtask_exec_step >= self.subtasks.count():
      raise IndexError("All subtasks have already been executed.")
    return self.subtasks[self.current_subtask_exec_step].description

  def get_subtask_answers(self)->list[Optional[str]]:
    return self.subtask_answers

  def get_total_subtask_exec_step(self)->int:
    return self.total_subtask_exec_step

  def get_current_subtask_exec_step(self)->int:
    return self.current_subtask_exec_step

  def get_token_usages(self)->dict:
    return self.token_usages