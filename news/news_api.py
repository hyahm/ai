from newsapi import NewsApiClient
from dotenv import load_dotenv
import os
# Init

load_dotenv()
apikey = os.getenv("api_key")
newsapi = NewsApiClient(api_key=apikey)

# /v2/top-headlines
# top_headlines = newsapi.get_top_headlines(q='bitcoin',
#                                           sources='bbc-news,the-verge',
#                                           category='business',
#                                           language='zh',
#                                           country='us')

# /v2/everything
all_articles = newsapi.get_everything(q='ai',
                                      sources='bbc-news,the-verge',
                                      domains='bbc.co.uk,techcrunch.com',
                                      from_param='2017-12-01',
                                      to='2017-12-12',
                                      language='zh',
                                      sort_by='relevancy',
                                      page=2)

print(all_articles)
# /v2/top-headlines/sources
# sources = newsapi.get_sources()
# print(sources)