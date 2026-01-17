from typing import Any, Callable
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage
from langchain_core.messages import BaseMessage

@wrap_tool_call
def handle_tool_errors(request: Any, handler: Callable[[Any], BaseMessage]) -> BaseMessage:
  """Handle tool execution errors with custom messages."""
  try:
    return handler(request)
  except Exception as e:
    return ToolMessage(content=f"Error: Please check your input and try again. ({str(e)})",
                       tool_call_id=request.tool_call["id"])