from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=api_key
)


print("Loading PDF...")
loader = PyPDFLoader("bitcoin.pdf")
documents = loader.load()
print(f"Loaded {len(documents)} pages")


splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks")


print("Creating embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vectorstore = FAISS.from_documents(chunks, embeddings)
print("Vector database ready.")


history = [
    SystemMessage(content="""You are an expert assistant on the Bitcoin whitepaper.
    Answer questions using ONLY the context provided.
    If the answer is not in the context, say 'This is not covered in the whitepaper.'
    Be precise and cite specific details from the document.""")
]

def ask(question):
    
    relevant_chunks = vectorstore.similarity_search(question, k=3)
    context = "\n\n".join([chunk.page_content for chunk in relevant_chunks])

    
    message = HumanMessage(content=f"""Context from Bitcoin whitepaper:
{context}

Question: {question}""")

    
    history.append(message)

    
    response = llm.invoke(history)

    
    history.append(AIMessage(content=response.content))

    return response.content


print("\n" + "="*50)
print("Bitcoin Whitepaper Assistant")
print("Ask anything about the Bitcoin whitepaper.")
print("Type 'quit' to exit.")


while True:
    question = input("You: ")
    if question.lower() == "quit":
        break
    answer = ask(question)
    print(f"\nAI: {answer}\n")
    print("-"*50)