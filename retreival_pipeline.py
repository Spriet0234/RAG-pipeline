from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

persistent_directory = "db/chroma_db"

#Load embeddings and vector store
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
    )

#Search for relevant documents
query = "When did santiago graduate from university"
retriever = db.as_retriever(search_kwargs={"k":3})

# retriever = db.as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={
#         "k":5,
#         "score_threshold":0.3 #only return chunks with cosine similarity >= 0.3
#     }
# )

relevant_docs = retriever.invoke(query)

print(f"User Query: {query}")

print("--- Context ---")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}")

#Combine the query and the relevant document contens 

combined_input = f"""Based on the followind documents, please answer this question: {query}

Documents:
{chr(10).join([f"-{doc.page_content}" for doc in relevant_docs])}

Please provide a clear, helpful answer using only the information from these documents. 
If you can't find the answer in the documents, say 
"I dont have enough information to answer the question based on the provided documents"

"""

model = ChatOpenAI(model="gpt-4o")
messages = [
    SystemMessage(content = "You are a helpful assistant."),
    HumanMessage(content=combined_input)
]

result = model.invoke(messages)

print("\n--- Generated Response ---")
print("Content only:")
print(result.content)