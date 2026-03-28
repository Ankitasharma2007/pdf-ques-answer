#Read PDFs
#Split text
#Create embeddings
#Store vectors


import os #navigate files in folder
from langchain_community.document_loaders import PyPDFLoader #read text from PDFs
from langchain_text_splitters import RecursiveCharacterTextSplitter #split large text into chunks
from langchain_community.vectorstores import FAISS #store vectors for fast search
from langchain_huggingface import HuggingFaceEmbeddings #convert text into vectors


def load_pdfs():

    documents = []

    pdf_folder = "data/pdfs"

    for file in os.listdir(pdf_folder):

        if file.endswith(".pdf"):

            loader = PyPDFLoader(os.path.join(pdf_folder, file))

            documents.extend(loader.load())

    return documents

def create_vector_db():

    docs = load_pdfs()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 200
        )
    
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_db = FAISS.from_documents(chunks, embeddings)

    vector_db.save_local("vector_db")

    print("vector database created")

if __name__ == "__main__":
    create_vector_db()


     