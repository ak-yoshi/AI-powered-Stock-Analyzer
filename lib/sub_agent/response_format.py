from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Optional

from lib.util.util import recursive_merge

class ExecTool(BaseModel):
  name: str = Field(..., description="The name of the tool to be executed.")
  args: dict = Field(..., description="The arguments required for the tool execution.")
  expected_return: str = Field(..., description="A description of the expected returning from the tool execution.")
  result: Optional[dict] = Field(default_factory=None, description="The result of the tool execution, if applicable.")

  def get_tool_call(self)->dict:
    return {"name": self.name, "args": self.args}

  def get_expected_return(self)->str:
    return self.expected_return

class ExecTools(BaseModel):
  contents: list[ExecTool]

  def __getitem__(self, index: int)->ExecTool:
    if index < 0 or self.count() <= index:
      raise IndexError("Index out of range.")
    return self.contents[index]

  def __setitem__(self, index: int, exec_tool: ExecTool):
    if index < 0 or self.count() <= index:
      return
    self.contents[index] = exec_tool

  def count(self)->int:
    return len(self.contents)

  def get_tool_results(self)->dict:
    return recursive_merge(*[self[i].result for i in range(self.count())])

class ExecWork(BaseModel):
  description: str = Field(..., description="A description of the work to be executed.")
  result: Optional[str] = Field(default_factory=None, description="The result of the work execution, if applicable.")

class ExecWorks(BaseModel):
  contents: list[ExecWork]

  def __getitem__(self, index: int)->ExecWork:
    if index < 0 or self.count() <= index:
      raise IndexError("Index out of range.")
    return self.contents[index]

  def __setitem__(self, index: int, exec_work: ExecWork):
    if index < 0 or self.count() <= index:
      return
    self.contents[index] = exec_work

  def count(self)->int:
    return len(self.contents)

  def get_work_results(self)->list[str]:
    return [self[i].result for i in range(self.count())]

class ExecPlanValidity(BaseModel):
  is_acceptable: bool = Field(..., description="Set to True if the execution plan is acceptable.")
  feedback: str = Field(..., description="Feedback on why the execution plan is or isn't acceptable.")

  def check_is_acceptable(self)->bool:
    return self.is_acceptable

class ExecToolValidity(BaseModel):
  is_acceptable: bool = Field(..., description="Set to True if the execution tools are acceptable.")
  feedback: str = Field(..., description="Feedback on why the execution tools are or aren't acceptable.")

  def check_is_acceptable(self)->bool:
    return self.is_acceptable

class ExecWorkValidity(BaseModel):
  is_acceptable: bool = Field(..., description="Set to True if the execution works are acceptable.")
  feedback: str = Field(..., description="Feedback on why the execution works are or aren't acceptable.")

  def check_is_acceptable(self)->bool:
    return self.is_acceptable

class ToolResultValidity(BaseModel):
  is_acceptable: bool = Field(..., description="Set to True if the tool result is acceptable.")
  feedback: str = Field(..., description="Feedback on why the tool result is or isn't acceptable.")
  modified_exec_tool: ExecTool = Field(..., description="The modified exec-tool.")

  def check_is_acceptable(self)->bool:
    return self.is_acceptable

  def get_modified_tool_call(self)->dict:
    return self.modified_exec_tool.get_tool_call()