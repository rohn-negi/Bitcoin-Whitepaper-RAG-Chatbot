# Bitcoin Whitepaper RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about the Bitcoin whitepaper. Powered by Groq LLM and FAISS vector search — answers are strictly grounded in the document, no hallucinations.

## How It Works

1. **Load** — PyPDFLoader reads the Bitcoin whitepaper PDF
2. **Split** — Document is split into 500 character chunks with overlap
3. **Embed** — Each chunk is converted to a vector using HuggingFace embeddings
4. **Store** — Vectors are stored in a FAISS vector database
5. **Query** — User question is matched to top 3 relevant chunks
6. **Answer** — Relevant chunks are sent to the LLM as context for a grounded response

## Features

- PDF loading and processing
- Semantic search using sentence transformers
- Context-aware responses using Groq LLM
- Conversation memory across questions
- Strictly grounded answers — will not hallucinate outside the document

## Tech Stack

- Python 3
- LangChain — RAG pipeline framework
- Groq — LLM inference (Llama 3.1)
- FAISS — Vector database
- HuggingFace Sentence Transformers — Embeddings
- PyPDF — PDF loading

## Project Structure

```
bitcoin-rag-chatbot/
├── rag_pdf.py           # Main application
├── bitcoin.pdf          # Knowledge base
├── requirements.txt     # Dependencies
├── .env                 # API keys (not committed)
├── .gitignore           # Ignores .env and __pycache__
└── README.md            # Documentation
```

## Setup

1. Install dependencies:
```
pip install -r requirements.txt
```

2. Create a `.env` file:
```
GROQ_API_KEY=your_groq_api_key_here
PINECONE_API_KEY=your_key 
```

3. Run the chatbot:
```
python rag_pdf.py
```

## Example

```
Bitcoin Whitepaper Assistant
Ask anything about the Bitcoin whitepaper.
Type 'quit' to exit.

You: What problem does Bitcoin solve?
AI: Bitcoin solves the problem of requiring a trusted central authority
    to prevent double-spending in electronic cash transactions.

You: Who wrote this paper?
AI: This is not covered in the whitepaper.
```

## System Behaviour

The assistant answers strictly from the whitepaper. If information is not present in the document, it responds with:

"This is not covered in the whitepaper."