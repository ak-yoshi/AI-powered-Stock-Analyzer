from collections.abc import Mapping

def merge(d1: dict, d2: dict) -> dict:
  result = dict(d1)
  for key, value in d2.items():
    if key in result:
      if isinstance(result[key], Mapping) and isinstance(value, Mapping):
        result[key] = merge(result[key], value)
      elif isinstance(result[key], list) and isinstance(value, list):
        result[key] = result[key] + value
      else:
        result[key] = value
    else:
      result[key] = value
  return result

def recursive_merge(*dicts: list[dict]) -> dict:
  result = {}
  for d in dicts:
    result = merge(result, d)
  return result