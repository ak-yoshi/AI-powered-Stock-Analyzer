from __future__ import annotations

from pydantic import BaseModel
from typing import Optional

class SubAgentInputState(BaseModel):
  subtask_description: str
  basic_knowledge: str

class SubAgentPrivateState(BaseModel):
  prerequisite_knowledge: Optional[str] = None
  exec_plan: Optional[str] = None

class SubAgentOutputState(BaseModel):
  subtask_answer: Optional[str] = None

class SubAgentState(SubAgentInputState, SubAgentPrivateState, SubAgentOutputState):
  def get_subtask_description(self)->str:
    return self.subtask_description

  def get_basic_knowledge(self)->str:
    return self.basic_knowledge

  def get_prerequisite_knowledge(self)->str:
    return self.prerequisite_knowledge