import os
import glob
import inspect
from jinja2 import Template

from lib.util.timer import get_date, get_time

def read_prompt(filepath: str):
  with open(filepath, "r") as f:
    return f.read()

def convert_camel_to_snake(name: str)->str:
  return "".join(["_" + c.lower() if c.isupper() else c for c in name]).lstrip("_")

class PromptLoader:
  def __init__(self, dirpath: str)->None:
    self._prompts = {}
    filepaths = glob.glob(os.path.join(dirpath, "*.prompt"), recursive=True)
    for filepath in filepaths:
      chain_name = os.path.splitext(os.path.basename(filepath))[0]
      self._prompts[chain_name] = read_prompt(filepath)

  def get_system_prompt(self, **kwargs)->str:
    kwargs["date"] = get_date()
    kwargs["time"] = get_time()
    return Template(source=self._prompts["system"]).render(**kwargs)

  def get_user_prompt(self, **kwargs)->str:
    frame = inspect.currentframe().f_back
    chain_name = convert_camel_to_snake(frame.f_locals["self"].__class__.__name__)
    return Template(source=self._prompts[chain_name]).render(**kwargs)


if __name__ == "__main__":
  class DummyNodeChain:
    def __init__(self, prompt_loader: PromptLoader)->None:
      self.prompt_loader = prompt_loader

    def invoke(self)->None:
      for call_count in range(3):
        print(self.prompt_loader.get_user_prompt(call_count=call_count))

  class DummyAgent:
    def __init__(self)->None:
      self.prompt_loader = PromptLoader(dirpath="prompt/dummy_agent")
      self.node_chain = DummyNodeChain(prompt_loader=self.prompt_loader)
      print(self.prompt_loader.get_system_prompt())

    def invoke(self)->None:
        self.node_chain.invoke()

  agent = DummyAgent()
  agent.invoke()