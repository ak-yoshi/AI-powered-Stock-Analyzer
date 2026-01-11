from __future__ import annotations

from pydantic import BaseModel
from typing import Optional

class MainAgentInputState(BaseModel):
  task: str
  basic_knowledge: str

class MainAgentPrivateState(BaseModel):
  exec_plan: Optional[str] = None

class MainAgentOutputState(BaseModel):
  final_answer: Optional[str] = None

class MainAgentState(MainAgentInputState, MainAgentPrivateState, MainAgentOutputState):
  def get_task(self)->str:
    return self.task

  def get_basic_knowledge(self)->str:
    return self.basic_knowledge