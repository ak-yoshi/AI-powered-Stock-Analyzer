import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

def load_env(target: str)->tuple[str, str, str]:
  load_dotenv()
  if target == "openai":
    model_name = os.getenv("OPENAI_MODEL_NAME")
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
  elif target == "google":
    model_name = os.getenv("GOOGLE_MODEL_NAME")
    api_key = os.getenv("GOOGLE_API_KEY")
    base_url = None
  else:
    raise ValueError("Invalid target was provided.")
  return model_name, api_key, base_url

def get_llm_model(target: str, temperature: float=0.0):
  model_name, api_key, base_url = load_env(target)
  if target == "openai":
    return ChatOpenAI(model_name=model_name,
                      openai_api_key=api_key,
                      base_url=base_url,
                      temperature=temperature)
  elif target == "google":
    os.environ["GOOGLE_API_KEY"] = api_key
    return ChatGoogleGenerativeAI(model=model_name,
                                  temperature=temperature)
  else:
    raise ValueError("Invalid target was provided.")


if __name__ == "__main__":
  openai_llm = get_llm_model("openai")
  print(openai_llm.invoke("Hello, world!").content)
  google_llm = get_llm_model("google")
  print(google_llm.invoke("Hello, world!").content)