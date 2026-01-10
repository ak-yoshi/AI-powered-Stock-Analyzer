from __future__ import annotations

from pydantic import BaseModel
from typing import Optional

class MainAgentInputState(BaseModel):
  task: str
  basic_knowledge: str

class MainAgentPrivateState(BaseModel):
  pass

class MainAgentOutputState(BaseModel):
  final_answer: Optional[str] = None

class MainAgentState(MainAgentInputState, MainAgentPrivateState, MainAgentOutputState):
  pass