from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

def create_system_message(content: str)->SystemMessage:
  return SystemMessage(content=content)

def create_user_message(content: str)->HumanMessage:
  return HumanMessage(content=content)

def create_ai_message(content: str)->AIMessage:
  return AIMessage(content=content)