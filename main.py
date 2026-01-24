import sys
sys.path.append("..")

from lib.model.model import get_llm_model
from lib.main_agent.main_agent import MainAgent

def read_prompt(filepath):
  with open(filepath, "r") as f:
    return f.read()

def output_content(filepath, content):
  with open(filepath, "w") as f:
    f.write(content)

if __name__ == "__main__":
  model = get_llm_model(target="openai")
  agent = MainAgent(model=model)
  task = read_prompt("input/instruction.prompt")
  basic_knowledge = read_prompt("input/basic_knowledge.prompt")
  response = agent.invoke(task=task,
                          basic_knowledge=basic_knowledge)
  output_content("report.md", response["final_answer"])