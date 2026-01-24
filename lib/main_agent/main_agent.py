from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import InMemorySaver

from lib.main_agent.state import MainAgentState, MainAgentInputState, MainAgentOutputState
from lib.main_agent.chain.exec_plan_creator import ExecPlanCreator
from lib.main_agent.chain.subtask_creator import SubtaskCreator
from lib.main_agent.chain.subtask_executor import SubtaskExecutor
from lib.main_agent.chain.answer_creator import AnswerCreator
from lib.prompt.prompt_loader import PromptLoader

RECURSION_LIMIT = 1000

class MainAgent:
  def __init__(self, model)->None:
    self._model = model
    self._prompt_loader = PromptLoader("prompt/main_agent")
    self._checkpointer = InMemorySaver()
    self._exec_plan_creator = ExecPlanCreator(model=self._model,
                                              prompt_loader=self._prompt_loader)
    self._subtask_creator = SubtaskCreator(model=self._model,
                                           prompt_loader=self._prompt_loader)
    self._subtask_executor = SubtaskExecutor(model=self._model)
    self._answer_creator = AnswerCreator(model=self._model,
                                         prompt_loader=self._prompt_loader)
    self._graph = self._create_graph()

  def invoke(self, task: str, basic_knowledge: str)->dict:
    return self._graph.invoke(input=MainAgentInputState(task=task,
                                                        basic_knowledge=basic_knowledge),
                              config={"recursion_limit": RECURSION_LIMIT,
                                      "configurable": {"thread_id": "main_agent"}})

  def get_checkpointer_list(self):
    return self._checkpointer.list(config={"configurable": {"thread_id": "main_agent"}})

  def _create_graph(self)->CompiledStateGraph:
    workflow = StateGraph(MainAgentState,
                          input_schema=MainAgentInputState,
                          output_schema=MainAgentOutputState)
    workflow.add_node("create_exec_plan", self._exec_plan_creator)
    workflow.add_node("create_subtasks", self._subtask_creator)
    workflow.add_node("execute_subtask", self._subtask_executor)
    workflow.add_node("create_answer", self._answer_creator)
    workflow.set_entry_point("create_exec_plan")
    graph = workflow.compile(checkpointer=self._checkpointer)
    return graph


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  model = get_llm_model(target="openai")
  agent = MainAgent(model=model)
  result = agent.invoke(task="Explain the stock chart pattern of AAPL based on the moving averages, MACD, and RSI indicators.",
                        basic_knowledge="The following knowledges are useful for stock chart analysis.\
                                         1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                         2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                         3. If RSI is above 70, the stock is considered overbought; below 30, oversold.")
  for checkpinter in agent.get_checkpointer_list():
    print(checkpinter.checkpoint)
  print(result["final_answer"])
  print(result["token_usages"])