from typing import Literal

from langgraph.types import Command
from langchain_core.runnables.config import RunnableConfig

from lib.main_agent.state import MainAgentState
from lib.sub_agent.sub_agent import SubAgent

class SubtaskExecutor:
  def __init__(self, model)->None:
    self._model = model

  def __call__(self, state: MainAgentState, config: RunnableConfig|None = None)->Command[Literal["execute_subtask", "create_answer"]]:
    subtask_description = state.get_subtask_description()
    basic_knowledge = state.get_basic_knowledge()
    subtask_answer, token_usages = self._run(subtask_description=subtask_description,
                                             basic_knowledge=basic_knowledge)
    total_subtask_exec_step = state.get_total_subtask_exec_step()
    next_subtask_exec_step = state.get_current_subtask_exec_step() + 1
    current_token_usages = state.get_token_usages()
    if next_subtask_exec_step < total_subtask_exec_step:
      return Command(goto="execute_subtask",
                     update={"subtask_answers": [subtask_answer],
                             "current_subtask_exec_step": next_subtask_exec_step,
                             "token_usages": current_token_usages+token_usages})
    else:
      return Command(goto="create_answer",
                     update={"subtask_answers": [subtask_answer],
                             "current_subtask_exec_step": next_subtask_exec_step,
                             "token_usages": current_token_usages+token_usages})

  def _run(self, subtask_description: str, basic_knowledge: str)->str:
    sub_agent = SubAgent(model=self._model)
    response = sub_agent.invoke(subtask_description=subtask_description,
                                basic_knowledge=basic_knowledge)
    subtask_answer = response["subtask_answer"]
    token_usages = response["token_usages"]
    return subtask_answer, token_usages


if __name__ == "__main__":
  from lib.model.model import get_llm_model
  from lib.main_agent.response_format import Subtask, Subtasks
  model = get_llm_model(target="openai")
  chain = SubtaskExecutor(model=model)
  result = chain(MainAgentState(task="Explain the stock chart pattern of AAPL based on the moving averages, MACD, and RSI indicators.",
                                basic_knowledge="The following knowledges are useful for stock chart analysis.\
                                                 1. If the 5-day moving average crosses above the 25-day moving average, it is a bullish signal.\
                                                 2. If MACD is above the signal line, it is a bullish signal; below, bearish.\
                                                 3. If RSI is above 70, the stock is considered overbought; below 30, oversold.",
                                subtasks=Subtasks(contents=[Subtask(description="**Subtask 1: Moving Averages Analysis for AAPL**\
                                                                                 **Prerequisites:**\
                                                                                 - Access to historical stock price data for AAPL (daily open, high, low, close prices, and volume for the last 6 months).\
                                                                                 - Knowledge of moving averages (MA).\
                                                                                 - Tools for data analysis (e.g., Python, R, or Excel).\
                                                                                 **Workflow:**\
                                                                                 1. Acquire the historical stock price data for AAPL for the last 6 months.\
                                                                                 2. Calculate the 50-day moving average (MA) and the 200-day moving average (MA) using the acquired data.\
                                                                                 3. Analyze the moving averages to identify crossover points:\
                                                                                  - Determine when the 50-day MA crosses above the 200-day MA (bullish signal).\
                                                                                  - Determine when the 50-day MA crosses below the 200-day MA (bearish signal).\
                                                                                 4. Interpret the implications of these crossover points for AAPL's stock trend.\
                                                                                **Expected Output:**\
                                                                                - A detailed analysis of the moving averages, including identified crossover points, their dates, and interpretations of what these patterns suggest about AAPL's stock trend.\
                                                                                - The output must be produced in Markdown format, including any relevant graphs or visualizations of the moving averages."),
                                                            Subtask(description="**Subtask 2: MACD Analysis for AAPL**\
                                                                                **Prerequisites:**\
                                                                                - Access to historical stock price data for AAPL (same dataset as Subtask 1).\
                                                                                - Knowledge of the MACD (Moving Average Convergence Divergence) indicator.\
                                                                                - Tools for data analysis (e.g., Python, R, or Excel).\
                                                                                **Workflow:**\
                                                                                1. Using the historical stock price data for AAPL, calculate the MACD line and the signal line.\
                                                                                2. Identify the points where the MACD line crosses above the signal line (bullish signal) and below the signal line (bearish signal).\
                                                                                3. Analyze these crossover points for their implications on AAPL's stock trend.\
                                                                                4. Assess the MACD histogram to evaluate the strength of the trend and any divergences from the price action.\
                                                                                **Expected Output:**\
                                                                                - An analytical report on the MACD indicator, including crossover points, their implications, and any significant divergences observed.\
                                                                                - The output must be produced in Markdown format, including any relevant graphs or visualizations of the MACD."),
                                                            Subtask(description="**Subtask 3: RSI Analysis for AAPL**\
                                                                                 **Prerequisites:**\
                                                                                 - Access to historical stock price data for AAPL (same dataset as Subtask 1).\
                                                                                 - Knowledge of the RSI (Relative Strength Index) indicator.\
                                                                                 - Tools for data analysis (e.g., Python, R, or Excel).\
                                                                                 **Workflow:**\
                                                                                 1. Calculate the RSI for AAPL using the historical stock price data, focusing on a standard period of 14 days.\
                                                                                 2. Identify overbought conditions (RSI above 70) and oversold conditions (RSI below 30) based on the RSI values.\
                                                                                 3. Analyze the corresponding price movements for these conditions.\
                                                                                 4. Look for divergences between the RSI and the stock price to identify potential reversal points.\
                                                                                **Expected Output:**\
                                                                                - A comprehensive analysis of the RSI, including identified overbought and oversold conditions, their dates, and interpretations of potential price movements.\
                                                                                - The output must be produced in Markdown format, including any relevant graphs or visualizations of the RSI.")])))
  print(result)