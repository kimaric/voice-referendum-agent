
from agent import load_database, search_documents

collection = load_database()

results = search_documents(
    collection,
    query="constitutional recognition",
    country="canada"
)

for result in results:
    print(result["country"])
    print(result["source"])
    print(result["text"])
    print("--------------------")
