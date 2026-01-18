from datetime import date, datetime

def get_date()->str:
  return date.today().strftime("%Y-%m-%d")

def get_time()->str:
  return datetime.now().strftime("%H:%M:%S")

if __name__ == "__main__":
  print(get_date())
  print(get_time())