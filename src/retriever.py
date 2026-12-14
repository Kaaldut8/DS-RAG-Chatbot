import glob

from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = "data/"
DB_DIR = "chroma_store"

from dotenv import load_dotenv
load_dotenv()

def load_books():

    docs = []
    for path in glob.glob(f"{DATA_DIR}/*.pdf"):
        print(f"Loading book: {path}")
        loader = PyPDFLoader(path)
        book_docs = loader.load()
        for doc in book_docs:
            doc.page_content = doc.page_content.encode("utf-8", errors="replace").decode("utf-8")
            doc.metadata.update({
                "book": Path(path).stem,
                "source": path,
                "page": doc.metadata.get("page", 0) + 1,
            })
        docs.extend(book_docs)

    return docs



def load_store():
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", output_dimensionality=1536)

    store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    if store._collection.count() > 0:
        print("Chroma store already exists.")
        return store

    docs = load_books()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    ).split_documents(docs)

    print("Pages:", len(docs))
    print("Chunks:", len(chunks))

    return Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)



def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 10})



if __name__ == "__main__":
    retriever = build_retriever()

    results = retriever.invoke("what is Supervised Learning?")

    for r in results:
        print(f"{r.page_content[:150]}...\n")