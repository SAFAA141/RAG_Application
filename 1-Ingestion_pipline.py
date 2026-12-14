import os
from  langchain_community.document_loaders import PyPDFLoader ,TextLoader , DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter ,RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma 
from langchain_huggingface import HuggingFaceEmbeddings


def load_documents(docs_path="docs"):
    """"load all text files from the docs directory"""
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"the directory{docs_path}does not exists , please create it and add it ")
    loader=DirectoryLoader(
        path=docs_path,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )
    documents=loader.load()
    if len(documents)==0:
        raise FileNotFoundError(f"no file exists in {docs_path}")

    return documents


def split_documents(documents, chunk_size=1000,chunk_overlap=150):
    text_splitter= RecursiveCharacterTextSplitter (
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n","\n","."," ",""]
    )
    chunks=text_splitter.split_documents(documents)
    for i , chunk in enumerate(chunks[:5]):
        print(f"---chunk{i+1}---")
        print(f"source {chunk.metadata['source']}")
        print(f"length {len(chunk.page_content)}")
        print(f"Context :")
        print(chunk.page_content)
        print("-"*20)
    return chunks

def create_vector_store(chunks,persist_directory="db/chroma_db_v3"):
    #persist_directory="db/chroma_db" la database ou on va la cree 
    embedding_model= HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    vectorstore=Chroma.from_documents(
     documents=chunks,
     embedding=embedding_model,
     persist_directory=persist_directory,
     collection_metadata={"hnsw:space":'cosine'}
    )
    print("vetors created ")
    return vectorstore


def main():
    print("main function")
    documents=load_documents(docs_path="docs")
    chunks=split_documents(documents)
    vectorstore=create_vector_store(chunks)

if __name__ == "__main__":
    main()