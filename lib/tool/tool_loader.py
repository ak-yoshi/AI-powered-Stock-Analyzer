from lib.tool.searcher import get_web_search_responces, get_web_content
from lib.tool.ticker import get_open_price_history, get_close_price_history, get_high_price_history, get_low_price_history, get_trading_volume,\
                            get_mean_average_price, get_moving_average_convergence_divergence, get_relative_strength_index,\
                            get_bollinger_bands, get_stochastic_oscillator, get_directional_move_index, get_volume_ratio
from lib.tool.visualizer import visualize_stock_chart, visualize_moving_average_chart, visualize_moving_average_convergence_divergence_chart, visualize_relative_strength_index_chart,\
                                visualize_bollinger_bands_chart, visualize_stochastic_oscillator_chart, visualize_directional_movement_index_chart, visualize_volume_ratio_chart

class ToolLoader:
  def __init__(self)->None:
    self._tools = []
    self._tools.append({"attribute": "searcher", "detail": get_web_search_responces})
    self._tools.append({"attribute": "searcher", "detail": get_web_content})
    self._tools.append({"attribute": "ticker", "detail": get_open_price_history})
    self._tools.append({"attribute": "ticker", "detail": get_close_price_history})
    self._tools.append({"attribute": "ticker", "detail": get_high_price_history})
    self._tools.append({"attribute": "ticker", "detail": get_low_price_history})
    self._tools.append({"attribute": "ticker", "detail": get_trading_volume})
    self._tools.append({"attribute": "ticker", "detail": get_mean_average_price})
    self._tools.append({"attribute": "ticker", "detail": get_moving_average_convergence_divergence})
    self._tools.append({"attribute": "ticker", "detail": get_relative_strength_index})
    self._tools.append({"attribute": "ticker", "detail": get_bollinger_bands})
    self._tools.append({"attribute": "ticker", "detail": get_stochastic_oscillator})
    self._tools.append({"attribute": "ticker", "detail": get_directional_move_index})
    self._tools.append({"attribute": "ticker", "detail": get_volume_ratio})
    self._tools.append({"attribute": "visualizer", "detail": visualize_stock_chart})
    self._tools.append({"attribute": "visualizer", "detail": visualize_moving_average_chart})
    self._tools.append({"attribute": "visualizer", "detail": visualize_moving_average_convergence_divergence_chart})
    self._tools.append({"attribute": "visualizer", "detail": visualize_relative_strength_index_chart})
    self._tools.append({"attribute": "visualizer", "detail": visualize_bollinger_bands_chart})
    self._tools.append({"attribute": "visualizer", "detail": visualize_stochastic_oscillator_chart})
    self._tools.append({"attribute": "visualizer", "detail": visualize_directional_movement_index_chart})
    self._tools.append({"attribute": "visualizer", "detail": visualize_volume_ratio_chart})

  def get_tools(self, attributes: list[str]|None=None)->list:
    return [tool["detail"] for tool in self._tools if tool["attribute"] in attributes or attributes == None]

  def get_available_tool_infos(self, attributes: list[str]|None=None)->list[dict]:
    return [{"name": tool["detail"].name, "description": tool["detail"].description} for tool in self._tools if tool["attribute"] in attributes or attributes == None]

  def invoke(self, name: str, args: dict, id: str, type: str)->dict:
    try:
      for tool in self._tools:
        if tool["detail"].name == name: return tool["detail"].invoke(args)
      return {"error": f"tool ({name}) not found. Select other tool."}
    except Exception as e:
      return {"Error": repr(e)}


if __name__ == "__main__":
  tool_loader = ToolLoader()
  print(tool_loader.get_available_tool_infos(["searcher", "ticker"]))
  print(tool_loader.invoke("get_close_price_history", {"ticker": "AAPL", "period": "3mo", "interval": "1d"}))
  print(tool_loader.invoke("invalid_tool_name", {}))