from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Optional

class Subtask(BaseModel):
  description: str = Field(..., description="A detailed-description of the subtask to be performed.")
  answer: Optional[str] = Field(default_factory=None, description="The answer or result of the subtask, if applicable.")

class Subtasks(BaseModel):
  contents: list[Subtask]

  def __getitem__(self, index: int)->Subtask:
    return self.contents[index]

  def count(self)->int:
    return len(self.contents)

  def get_subtask_answers(self)->list[Optional[str]]:
    return [subtask.answer for subtask in self.contents]

class ExecPlanValidity(BaseModel):
  is_acceptable: bool = Field(..., description="Set to True if the execution plan is acceptable.")
  feedback: str = Field(..., description="Feedback on why the execution plan is or isn't acceptable.")

  def check_is_acceptable(self)->bool:
    return self.is_acceptable

class SubtasksValidity(BaseModel):
  is_acceptable: bool = Field(..., description="Set to True if the subtasks are acceptable.")
  feedback: str = Field(..., description="Feedback on why the subtasks are or aren't acceptable.")

  def check_is_acceptable(self)->bool:
    return self.is_acceptable