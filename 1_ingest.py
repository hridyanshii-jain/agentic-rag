from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. PDF load karo (apni file ka naam yahan daalein)
loader = PyPDFLoader("data/sample.pdf") 
docs = loader.load()

# 2. PDF ko chhote chunks mein todo
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# 3. Embeddings banayo (yeh local chalega, free hai)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

# 4. ChromaDB mein save karo
vectorstore = Chroma.from_documents(
    documents=splits, 
    embedding=embeddings, 
    persist_directory="./chroma_db"
)

print("✅ PDF successfully database mein save ho gayi!")