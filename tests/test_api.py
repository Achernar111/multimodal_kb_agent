import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.vector_store import VectorStoreManager
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def ingest_directory(dir_path):
    vs = VectorStoreManager()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    for file in os.listdir(dir_path):
        if file.endswith(".txt"):
            loader = TextLoader(os.path.join(dir_path, file))
            docs = loader.load_and_split(text_splitter=splitter)
            for d in docs:
                d.metadata["source"] = file
            vs.add_texts([d.page_content for d in docs], [d.metadata for d in docs])
            print(f"Ingested {file} with {len(docs)} chunks")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    args = parser.parse_args()
    ingest_directory(args.dir)