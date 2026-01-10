from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from lib.main_agent.state import MainAgentState, MainAgentInputState, MainAgentOutputState

RECURSION_LIMIT = 1000

class MainAgent:
  def __init__(self, model)->None:
    self._model = model
    self._graph = self._create_graph()

  def invoke(self, task: str, basic_knowledge: str)->dict:
    return self._graph.invoke(input=MainAgentInputState(task=task,
                                                        basic_knowledge=basic_knowledge),
                              config={"recursion_limit": RECURSION_LIMIT})

  def _create_graph(self)->CompiledStateGraph:
    workflow = StateGraph(MainAgentState,
                          input_schema=MainAgentInputState,
                          output_schema=MainAgentOutputState)
    workflow.add_node("node", lambda state: state)
    workflow.set_entry_point("node")
    graph = workflow.compile()
    return graph


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  model = get_llm_model(target="openai")
  agent = MainAgent(model=model)
  result = agent.invoke(task="Explain the stock chart pattern of AAPL based on the moving averages, MACD, and RSI indicators.",
                        basic_knowledge="AAPL is Apple Inc., a technology company.")
  print(result)