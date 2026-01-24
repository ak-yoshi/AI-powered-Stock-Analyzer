from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage

from lib.util.message import create_system_message, create_user_message, create_ai_message

class MessageManager:
  def __init__(self)->None:
    self._messages = []
    self._callbacks = []

  def add_system_message(self, content: str)->None:
    self._messages.append(create_system_message(content))
  
  def add_user_message(self, content: str)->None:
    self._messages.append(create_user_message(content))

  def add_ai_message(self, content: str, callback: UsageMetadataCallbackHandler|None = None)->None:
    self._messages.append(create_ai_message(content))
    if callback is not None:
      self._callbacks.append(callback.usage_metadata)

  def get_messages(self)->list[BaseMessage]:
    return self._messages.copy()

  def get_system_messages(self)->list[SystemMessage]:
    return [message for message in self._messages if isinstance(message, SystemMessage)]

  def get_user_messages(self)->list[HumanMessage]:
    return [message for message in self._messages if isinstance(message, HumanMessage)]

  def get_ai_messages(self)->list[AIMessage]:
    return [message for message in self._messages if isinstance(message, AIMessage)]

  def get_token_usage(self)->dict:
    return {"input_tokens": sum([next(iter(callback.values()))["input_tokens"] for callback in self._callbacks]),
            "output_tokens": sum([next(iter(callback.values()))["output_tokens"] for callback in self._callbacks]),
            "total_tokens": sum([next(iter(callback.values()))["total_tokens"] for callback in self._callbacks])}

  def clear_messages(self)->None:
    self._messages.clear()


if __name__ == "__main__":
  message_manager = MessageManager()
  message_manager.add_system_message("You are a helpful assistant.")
  message_manager.add_user_message("Hello, how are you?")
  message_manager.add_ai_message("I'm doing well, thank you!")
  print(message_manager.get_messages())
  print(message_manager.get_system_messages())
  print(message_manager.get_user_messages())
  print(message_manager.get_ai_messages())
  message_manager.clear_messages()
  print(message_manager.get_messages())