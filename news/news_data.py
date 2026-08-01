import requests
from dotenv import load_dotenv
import os

load_dotenv()
apikey = os.getenv("news_data_key")
url = f"https://newsdata.io/api/1/latest?apikey={apikey}"
response = requests.get(url)
data = response.json()
print(data)