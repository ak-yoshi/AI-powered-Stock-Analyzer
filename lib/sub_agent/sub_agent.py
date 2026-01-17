from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import InMemorySaver

from lib.sub_agent.state import SubAgentState, SubAgentInputState, SubAgentOutputState
from lib.prompt.prompt_loader import PromptLoader

RECURSION_LIMIT = 1000

class SubAgent:
  def __init__(self, model)->None:
    self._model = model
    self._prompt_loader = PromptLoader("prompt/sub_agent")
    self._checkpointer = InMemorySaver()
    self._graph = self._create_graph()

  def invoke(self, subtask_description: str, basic_knowledge: str)->dict:
    return self._graph.invoke(input=SubAgentInputState(subtask_description=subtask_description,
                                                       basic_knowledge=basic_knowledge),
                              config={"recursion_limit": RECURSION_LIMIT,
                                      "configurable": {"thread_id": "sub_agent"}})

  def get_checkpointer_list(self):
    return self._checkpointer.list(config={"configurable": {"thread_id": "sub_agent"}})

  def _create_graph(self)->CompiledStateGraph:
    workflow = StateGraph(SubAgentState,
                          input_schema=SubAgentInputState,
                          output_schema=SubAgentOutputState)
    workflow.add_node("node", lambda state: state)
    workflow.set_entry_point("node")
    graph = workflow.compile(checkpointer=self._checkpointer)
    return graph


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  model = get_llm_model(target="openai")
  agent = SubAgent(model=model)
  result = agent.invoke(subtask_description="Explain the stock chart pattern of AAPL based on the moving averages.",
                        basic_knowledge="1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                         2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                         3. If RSI is above 70, the stock is considered overbought; below 30, oversold.")
  print(result)