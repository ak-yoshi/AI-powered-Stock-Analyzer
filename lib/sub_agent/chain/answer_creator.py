from typing import Literal

from langchain.agents import create_agent
from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from lib.sub_agent.state import SubAgentState
from lib.prompt.prompt_loader import PromptLoader
from lib.tool.tool_loader import ToolLoader
from lib.util.message import create_user_message

class AnswerCreator:
  def __init__(self, model, prompt_loader: PromptLoader, tool_loader: ToolLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._checkpointer = InMemorySaver()
    self._answer_agent = create_agent(model=self._model,
                                      system_prompt=self._prompt_loader.get_system_prompt(),
                                      tools=tool_loader.get_tools(["visualizer"]),
                                      checkpointer=self._checkpointer)

  def __call__(self, state: SubAgentState, config: RunnableConfig)->Command[Literal["__end__"]]:
    subtask_description = state.get_subtask_description()
    work_results = state.get_work_results()
    subtask_answer = self._run(subtask_description=subtask_description,
                               work_results=work_results)
    return Command(goto="__end__",
                   update={"subtask_answer": subtask_answer})

  def _run(self, subtask_description: str, work_results: list[str])->str:
    messages = [create_user_message(self._prompt_loader.get_user_prompt(mode="answer",
                                                                        subtask_description=subtask_description,
                                                                        work_results=work_results))]
    answer = self._answer_agent.invoke({"messages": messages},
                                       {"configurable": {"thread_id": "answer_creator"}})
    subtask_answer = answer["messages"][-1].content
    return subtask_answer