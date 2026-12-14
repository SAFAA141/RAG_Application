from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

persist_directory="db/chroma_db_v3"

embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

db=Chroma(
     persist_directory=persist_directory,
     embedding_function=embeddings
)
model= ChatOllama(
        model="llama3.1:latest",
        temperature=0
                   )
chat_history=[]
def ask_question(user_question):
    print(f"you asked :{user_question} ")
    if chat_history :
        message=[SystemMessage(content="given the chat hostory reformulate the ne new question")              
       ]+chat_history+[HumanMessage(content=user_question)]
        result=model.invoke(message)
        search_question=result.content.strip()
    else:
         search_question=user_question
   #recherche des docs convenables :
    retriever = db.as_retriever(search_kwargs={"k":5})
    docs=retriever.invoke(search_question)

    combined_input=f"""givent these documents answer the users question here is the query {search_question}
                   here are the docs:
                   {"\n".join([f"{doc.page_content}" for doc in docs])}
                """
    message=[SystemMessage(content="""You are an assistant specialized in answering questions based on provided documents.

                         Instructions:
                           - Answer using only the information provided in the context.
                           - Do not add information from your general knowledge.
                           - If the answer cannot be found in the context, clearly state that the information is not available in the provided documents.
                           - Avoid repetitions.
                           - Provide clear, concise, and well-structured answers.""")]+ chat_history + [HumanMessage(content=combined_input)]
    result=model.invoke(message)
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=result.content))
    print(result.content)



    
def start_chat():
        print("ask me questions , if you wanna exit type quit")
        while True:
            question=input("\n your question :")
            if question.lower()=="quit":
                print("good bye")
                break
            ask_question(question)

if __name__ == "__main__":
    start_chat()