from __future__ import annotations

from pydantic import BaseModel
from typing import Optional

from lib.main_agent.response_format import Subtask, Subtasks

class MainAgentInputState(BaseModel):
  task: str
  basic_knowledge: str

class MainAgentPrivateState(BaseModel):
  exec_plan: Optional[str] = None
  subtasks: Optional[Subtasks] = None
  total_subtask_exec_step: int = 0
  current_subtask_exec_step: int = 0

class MainAgentOutputState(BaseModel):
  final_answer: Optional[str] = None

class MainAgentState(MainAgentInputState, MainAgentPrivateState, MainAgentOutputState):
  def get_task(self)->str:
    return self.task

  def get_basic_knowledge(self)->str:
    return self.basic_knowledge

  def get_exec_plan(self)->str:
    return self.exec_plan

  def get_subtasks(self)->Subtasks:
    return self.subtasks

  def get_subtask_description(self)->str:
    if self.subtasks is None:
      raise ValueError("Subtasks have not been created yet.")
    if self.current_subtask_exec_step >= self.subtasks.count():
      raise IndexError("All subtasks have already been executed.")
    return self.subtasks[self.current_subtask_exec_step].description

  def get_subtask_answers(self)->list[Optional[str]]:
    if self.subtasks is None:
      raise ValueError("Subtasks have not been created yet.")
    return self.subtasks.get_subtask_answers()

  def get_total_subtask_exec_step(self)->int:
    return self.total_subtask_exec_step

  def get_current_subtask_exec_step(self)->int:
    return self.current_subtask_exec_step