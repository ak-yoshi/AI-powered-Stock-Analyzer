import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from itertools import islice

from langchain.tools import tool

@tool
def get_web_search_responces(query: str, timelimit: str, max_result_num: int=5)->dict:
  """
  get responces obtained by web search with the given keyword
  Args:
    query: keyword to search
    timelimit: time limit to search (e.g., "d" for one day, "w" for one week, "m" for one month, "y" for one year, or "YYYY-MM-DD..YYYY-MM-DD" for specific period)
    max_result_num: maximum number of results
  Result:
    search results
  """
  with DDGS() as ddgs:
    responces = ddgs.text(query, region="jp-jp", timelimit=timelimit, safesearch="off")
    search_results = []
    for r in islice(responces, max_result_num):
      title = r.get("title", "")
      content = r.get("body", "")
      url = r.get("href", "")
      search_results.append({"title": title, "url": url, "content": content})
    return {"search_results": search_results}

@tool
def get_web_content(url: str)->dict:
  """
  get web content from the given url
  Args:
    url: target url
  Result:
    search results
  """
  content = "" if not url else BeautifulSoup(requests.get(url).text, "html.parser").get_text()
  return {"search_results": [{"url": url, "content": content}]}


if __name__ == "__main__":
  print(get_web_search_responces.invoke({"query": "AAPL", "timelimit": "d", "max_result_num": 5}))
  print(get_web_content.invoke({"url": "https://www.apple.com/"}))