from __future__ import annotations

from operator import add
from pydantic import BaseModel
from typing import Optional, Sequence, Annotated

from lib.sub_agent.response_format import ExecTools, ExecWorks

class SubAgentInputState(BaseModel):
  subtask_description: str
  basic_knowledge: str

class SubAgentPrivateState(BaseModel):
  prerequisite_knowledge: Optional[str] = None
  exec_plan: Optional[str] = None
  exec_tools: Optional[ExecTools] = None
  exec_works: Optional[ExecWorks] = None
  tool_results: Annotated[Sequence[Optional[dict]], add] = []
  work_results: Annotated[Sequence[Optional[str]], add] = []
  total_tool_exec_step: int = 0
  total_work_exec_step: int = 0
  current_tool_exec_step: int = 0
  current_work_exec_step: int = 0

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

  def get_tool_description(self)->str:
    return self.exec_tools[self.current_tool_exec_step].get_description()

  def get_expected_return(self)->str:
    return self.exec_tools[self.current_tool_exec_step].get_expected_return()

  def get_tool_results(self)->dict:
    return self.exec_tools.get_tool_results()

  def get_work_description(self)->str:
    return self.exec_works[self.current_work_exec_step].description

  def get_work_results(self)->list[str]:
    return self.exec_works.get_work_results()

  def get_exec_works(self)->ExecWorks:
    return self.exec_works

  def get_total_tool_exec_step(self)->int:
    return self.total_tool_exec_step

  def get_total_work_exec_step(self)->int:
    return self.total_work_exec_step

  def get_current_tool_exec_step(self)->int:
    return self.current_tool_exec_step
  
  def get_current_work_exec_step(self)->int:
    return self.current_work_exec_step
