from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.checkpoint.memory import InMemorySaver

from lib.sub_agent.state import SubAgentState, SubAgentInputState, SubAgentOutputState
from lib.sub_agent.chain.knowledge_extractor import KnowledgeExtractor
from lib.sub_agent.chain.exec_plan_creator import ExecPlanCreator
from lib.sub_agent.chain.exec_tool_creator import ExecToolCreator
from lib.sub_agent.chain.exec_work_creator import ExecWorkCreator
from lib.sub_agent.chain.tool_executor import ToolExecutor
from lib.sub_agent.chain.work_executor import WorkExecutor
from lib.sub_agent.chain.answer_creator import AnswerCreator
from lib.prompt.prompt_loader import PromptLoader
from lib.tool.tool_loader import ToolLoader

RECURSION_LIMIT = 1000

class SubAgent:
  def __init__(self, model)->None:
    self._model = model
    self._prompt_loader = PromptLoader("prompt/sub_agent")
    self._tool_loader = ToolLoader()
    self._checkpointer = InMemorySaver()
    self._knowledge_extractor = KnowledgeExtractor(model=self._model,
                                                   prompt_loader=self._prompt_loader)
    self._exec_plan_creator = ExecPlanCreator(model=self._model,
                                              prompt_loader=self._prompt_loader,
                                              tool_loader=self._tool_loader)
    self._exec_tool_creator = ExecToolCreator(model=self._model,
                                              prompt_loader=self._prompt_loader)
    self._exec_work_creator = ExecWorkCreator(model=self._model,
                                              prompt_loader=self._prompt_loader)
    self._tool_executor = ToolExecutor(model=self._model,
                                       prompt_loader=self._prompt_loader,
                                       tool_loader=self._tool_loader)
    self._work_executor = WorkExecutor(model=self._model,
                                       prompt_loader=self._prompt_loader)
    self._answer_creator = AnswerCreator(model=self._model,
                                         prompt_loader=self._prompt_loader,
                                         tool_loader=self._tool_loader)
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
    workflow.add_node("extract_knowledge", self._knowledge_extractor)
    workflow.add_node("create_plan", self._exec_plan_creator)
    workflow.add_node("create_tools", self._exec_tool_creator)
    workflow.add_node("create_works", self._exec_work_creator)
    workflow.add_node("execute_tool", self._tool_executor)
    workflow.add_node("execute_work", self._work_executor)
    workflow.add_node("create_answer", self._answer_creator)
    workflow.set_entry_point("extract_knowledge")
    graph = workflow.compile(checkpointer=self._checkpointer)
    return graph


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  model = get_llm_model(target="openai")
  agent = SubAgent(model=model)
  result = agent.invoke(subtask_description="Explain the stock chart pattern of AAPL based on the moving average lines.",
                        basic_knowledge="The following knowledges are useful for stock chart analysis.\
                                         1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                         2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                         3. If RSI is above 70, the stock is considered overbought; below 30, oversold.")
  print(result["subtask_answer"])
  print(result["token_usages"])