import os
from dotenv import load_dotenv
from langchain_core import embeddings
from pydantic.v1.types import T
load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from  langchain_pinecone import PineconeVectorStore

def main():
    
    loader = TextLoader(r"C:\Users\Home\Desktop\langchain-course\mediumblog1.txt", autodetect_encoding=True)
    document = loader.load()

    text_splitter = CharacterTextSplitter(chunk_size = 1000, chunk_overlap = 0)
    texts = text_splitter.split_documents(document)
    print(f"create {len(texts)} chunks")

    embeddings = OpenAIEmbeddings(openai_api_key=os.environ['OPENAI_API_KEY'])

    print("Ingesting ...")
    PineconeVectorStore.from_documents(texts, embeddings , index_name=os.environ['INDEX_NAME'] )
    print("finish")
    
if __name__ == "__main__":
    main()
