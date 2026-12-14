# PDF RAG Chatbot

## Project Overview

This project is a Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions about their content.

Instead of relying only on the language model's internal knowledge, the application retrieves relevant information from the uploaded documents and uses it to generate context-based answers.

## Features

- Upload multiple PDF documents.
- Extract text from PDF files.
- Split documents into smaller chunks.
- Generate embeddings using Hugging Face or OpenAI.
- Store and retrieve document embeddings using ChromaDB.
- Answer questions based on the uploaded documents.
- Maintain conversation history to handle follow-up and ambiguous questions.
- Use Llama 3.1 locally through Ollama or OpenAI models for answer generation.

## Technologies Used

- Python
- LangChain
- ChromaDB
- Hugging Face Embeddings
- OpenAI API
- Ollama (Llama 3.1)
- Streamlit

## Project Structure

```text
PDF-RAG-Chatbot/
│
├── app.py
├── ingestion_pipeline.py
├── retrieval_pipeline.py
```

## How It Works

The application follows three main steps:

### 1. Document Ingestion

- Users upload PDF documents.
- PyPDFLoader extracts the text from each PDF.
- The extracted documents are split into smaller chunks.
- Embeddings are generated for each chunk.
- The embeddings are stored in ChromaDB.

### 2. Document Retrieval

- The user's question is converted into an embedding.
- ChromaDB performs a similarity search to retrieve the most relevant chunks.
- The retrieved information is used as context for the language model.

### 3. Answer Generation

- The language model receives the user's question and the retrieved context.
- It generates an answer based on the information found in the documents.
- Conversation history is considered to understand follow-up questions and ambiguous queries.


## Future Improvements

- Improve document retrieval quality.
- Add support for more document formats.
- Experiment with different embedding models and language models.
- Improve answer accuracy and source references.

## Author

Engineering student interested in Data Science, Artificial Intelligence and Machine Learning.
