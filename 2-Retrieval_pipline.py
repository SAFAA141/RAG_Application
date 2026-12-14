from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv

load_dotenv()

persistent_directory = "db/chroma_db_v3"

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

db= Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space":"cosine"}
)

# test of quality of chunks retrieved 
print("Number of stored documents:", db._collection.count())

query = """How did Nvidia expand its business beyond the video game industry,
        and what are the main markets it entered?"""
retreiver=db.as_retriever(search_kwargs={"k":5} )
relevant_docs=retreiver.invoke(query)
results = db.similarity_search_with_score(
    query,
    k=5
)
for i,(doc,score) in enumerate(results):
    print(f"Document{i}:\n{score} :\n{doc.page_content}\n")
    print("-"*40)