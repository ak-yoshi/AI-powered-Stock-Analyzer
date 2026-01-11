from __future__ import annotations

from pydantic import BaseModel
from typing import Optional

from lib.main_agent.response_format import Subtasks

class MainAgentInputState(BaseModel):
  task: str
  basic_knowledge: str

class MainAgentPrivateState(BaseModel):
  exec_plan: Optional[str] = None
  subtasks: Optional[Subtasks] = None

class MainAgentOutputState(BaseModel):
  final_answer: Optional[str] = None

class MainAgentState(MainAgentInputState, MainAgentPrivateState, MainAgentOutputState):
  def get_task(self)->str:
    return self.task

  def get_basic_knowledge(self)->str:
    return self.basic_knowledge

  def get_exec_plan(self)->str:
    return self.exec_plan