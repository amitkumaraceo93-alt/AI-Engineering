from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from langchain_qdrant import QdrantVectorStore

load_dotenv()

file_paths = [
    Path(__file__).parent / "BP.pdf",
    Path(__file__).parent / "diabetes.pdf"
]

all_docs = []

for file_path in file_paths:
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    all_docs.extend(docs)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
splits = text_splitter.split_documents(all_docs)

print("Total pages loaded:", len(all_docs))
print("Total splits created:", len(splits))

# create a vector embeddings:
embedding_model1 = OpenAIEmbeddings(model="text-embedding-3-large")

vector_store=QdrantVectorStore.from_documents(
    documents=splits, 
    embedding=embedding_model1,
    url="http://localhost:6333",
    collection_name="Learning rag 2"
                               )

print("Vector store created successfully.")