from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=GROQ_API_KEY
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

pc = Pinecone(api_key=PINECONE_API_KEY)
INDEX_NAME = "bitcoin-rag"

if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

    loader = PyPDFLoader("bitcoin.pdf")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)

    vectorstore = PineconeVectorStore.from_documents(
        chunks,
        embeddings,
        index_name=INDEX_NAME
    )
else:
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=INDEX_NAME,
        embedding=embeddings
    )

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


print("Bitcoin Whitepaper Assistant (Powered by Pinecone)")
print("Type 'quit' to exit.")


while True:
    question = input("You: ")
    if question.lower() == "quit":
        break
    answer = ask(question)
    print(f"\nAI: {answer}\n")
    