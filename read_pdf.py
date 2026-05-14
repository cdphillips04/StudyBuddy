from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

loader = PyMuPDFLoader("exam_sections_networking.pdf")
data = loader.load()

# split text into chunks
split = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 150)
docs = split.split_documents(data)

# make embeddings to have vectors of text
embeddings = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')
# make indexes and save locally
db = FAISS.from_documents(docs, embeddings)
db.save_local('vectorstore')