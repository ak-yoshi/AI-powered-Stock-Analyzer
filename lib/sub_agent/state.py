from __future__ import annotations

from pydantic import BaseModel
from typing import Optional

from lib.sub_agent.response_format import ExecTools

class SubAgentInputState(BaseModel):
  subtask_description: str
  basic_knowledge: str

class SubAgentPrivateState(BaseModel):
  prerequisite_knowledge: Optional[str] = None
  exec_plan: Optional[str] = None
  exec_tools: Optional[ExecTools] = None
  total_tool_exec_step: int = 0
  current_tool_exec_step: int = 0

class SubAgentOutputState(BaseModel):
  subtask_answer: Optional[str] = None

class SubAgentState(SubAgentInputState, SubAgentPrivateState, SubAgentOutputState):
  def get_subtask_description(self)->str:
    return self.subtask_description

  def get_basic_knowledge(self)->str:
    return self.basic_knowledge

  def get_prerequisite_knowledge(self)->str:
    return self.prerequisite_knowledge

  def get_exec_plan(self)->str:
    return self.exec_plan

  def get_tool_call(self)->dict:
    return self.exec_tools[self.current_tool_exec_step].get_tool_call()

  def get_expected_return(self)->str:
    return self.exec_tools[self.current_tool_exec_step].get_expected_return()

  def get_tool_results(self)->dict:
    return self.exec_tools.get_tool_results()

  def get_exec_tools(self)->ExecTools:
    return self.exec_tools

  def get_total_tool_exec_step(self)->int:
    return self.total_tool_exec_step

  def get_current_tool_exec_step(self)->int:
    return self.current_tool_exec_step