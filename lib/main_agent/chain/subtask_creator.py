from typing import Literal

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from lib.main_agent.state import MainAgentState
from lib.main_agent.response_format import Subtasks, SubtasksValidity
from lib.prompt.prompt_loader import PromptLoader
from lib.util.message_manager import MessageManager

MAX_RETRY = 3

class SubtaskCreator:
  def __init__(self, model, prompt_loader: PromptLoader)->None:
    self._model = model
    self._prompt_loader = prompt_loader
    self._callback = UsageMetadataCallbackHandler()
    self._answer_llm = self._model.with_structured_output(Subtasks)
    self._reflection_llm = self._model.with_structured_output(SubtasksValidity)

  def __call__(self, state: MainAgentState, config: RunnableConfig|None = None)->Command[Literal["execute_subtask"]]:
    exec_plan = state.get_exec_plan()
    subtasks, token_usage = self._run(exec_plan=exec_plan)
    return Command(goto="execute_subtask",
                   update={"subtasks": subtasks,
                           "total_subtask_exec_step": subtasks.count(),
                           "token_usages": [{"create_subtasks": token_usage}]})

  def _run(self, exec_plan: str)->str:
    message_manager = MessageManager()
    message_manager.add_system_message(content=self._prompt_loader.get_system_prompt())
    message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="prerequisite",
                                                                                 exec_plan=exec_plan))
    for _ in range(MAX_RETRY):
      message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="answer"))
      answer = self._answer_llm.invoke(input=message_manager.get_messages(),
                                       config={"callbacks": [self._callback]})
      message_manager.add_ai_message(content=answer.model_dump_json(),
                                     callback=self._callback)
      message_manager.add_user_message(content=self._prompt_loader.get_user_prompt(mode="reflection"))
      reflection = self._reflection_llm.invoke(input=message_manager.get_messages(),
                                               config={"callbacks": [self._callback]})
      message_manager.add_ai_message(content=reflection.model_dump_json(),
                                     callback=self._callback)
      subtasks = answer
      subtasks_validity = reflection
      if subtasks_validity.check_is_acceptable():
        break
    return subtasks, message_manager.get_token_usage()


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  model = get_llm_model(target="openai")
  prompt_loader = PromptLoader("prompt/main_agent")
  chain = SubtaskCreator(model=model,
                         prompt_loader=prompt_loader)
  result = chain(MainAgentState(task="Explain the stock chart pattern of AAPL based on the moving averages, MACD, and RSI indicators.",
                                basic_knowledge="The following knowledges are useful for stock chart analysis.\
                                                 1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                                 2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                                 3. If RSI is above 70, the stock is considered overbought; below 30, oversold.",
                                exec_plan="#Subtask 1\
                                           Prerequisites: Access to historical stock price data for AAPL, knowledge of moving averages (MA), and tools for data analysis (e.g., Python, R, or Excel).\
                                           Work Description:\
                                           - Step 1: Acquire historical stock price data for AAPL, including daily open, high, low, close prices, and volume for a specified time frame (e.g., last 6 months).\
                                           - Step 2: Calculate the 50-day and 200-day moving averages for the AAPL stock price using the acquired data.\
                                           - Step 3: Analyze the moving averages to identify crossover points (e.g., when the 50-day MA crosses above or below the 200-day MA) and their implications for bullish or bearish trends.\
                                           Expected Output: A detailed analysis of the moving averages, including identified crossover points, their dates, and interpretations of what these patterns suggest about AAPL's stock trend.\n\
                                           # Subtask 2\
                                           Prerequisites: Access to historical stock price data for AAPL, knowledge of the MACD (Moving Average Convergence Divergence) indicator, and tools for data analysis.\
                                           Work Description:\
                                           - Step 1: Using the same historical stock price data for AAPL, calculate the MACD line and the signal line.\
                                           - Step 2: Identify the points where the MACD line crosses above or below the signal line and analyze these points for bullish or bearish signals.\
                                           - Step 3: Assess the MACD histogram to evaluate the strength of the trend and any divergences from the price action.\
                                           Expected Output: An analytical report on the MACD indicator, including crossover points, their implications, and any significant divergences observed.\n\
                                           # Subtask 3\
                                           Prerequisites: Access to historical stock price data for AAPL, knowledge of the RSI (Relative Strength Index) indicator, and tools for data analysis.\
                                           Work Description:\
                                           - Step 1: Calculate the RSI for AAPL using the historical stock price data, focusing on a standard period (e.g., 14 days).\
                                           - Step 2: Identify overbought (above 70) and oversold (below 30) conditions based on the RSI values and analyze the corresponding price movements.\
                                           - Step 3: Look for divergences between the RSI and the stock price to identify potential reversal points.\
                                          Expected Output: A comprehensive analysis of the RSI, including identified overbought and oversold conditions, their dates, and interpretations of potential price movements.\n\
                                           # Tasks to Be Performed by Yourself\
                                           - Compile the findings from all subtasks into a cohesive report that synthesizes insights from the moving averages, MACD, and RSI analyses.\
                                           - Provide a final interpretation of the overall stock chart pattern for AAPL based on the combined insights from the three indicators."))
  print(result)