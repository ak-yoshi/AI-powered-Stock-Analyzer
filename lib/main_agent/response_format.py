from __future__ import annotations

from pydantic import BaseModel, Field

class ExecPlanValidity(BaseModel):
  is_acceptable: bool = Field(..., description="Set to True if the execution plan is acceptable.")
  feedback: str = Field(..., description="Feedback on why the execution plan is or isn't acceptable.")

  def check_is_acceptable(self)->bool:
    return self.is_acceptable