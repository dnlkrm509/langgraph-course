import os
from dotenv import load_dotenv

load_dotenv()

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

PERSIST_DIRECTORY = "./.chroma"
COLLECTION_NAME = "rag-chroma"


def build_vectorstore() -> None:
    """Load the articles, split them into chunks and index the into Chroma"""
    docs = [
        UnstructuredLoader(
            web_url=url, chunking_strategy="basic", max_characters=1000000
        ).load()
        for url in urls
    ]

    docs_list = [item for sublist in docs for item in sublist]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=250, chunk_overlap=0
    )
    doc_splits = text_splitter.split_documents(docs_list)

    Chroma.from_documents(
        documents=doc_splits,
        collection_name=COLLECTION_NAME,
        embedding=OpenAIEmbeddings(),
        persist_directory=PERSIST_DIRECTORY
    )


if not os.path.isdir(PERSIST_DIRECTORY):
    build_vectorstore()


vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=OpenAIEmbeddings()
)
# Get total number of stored chunks
total_docs = vectorstore._collection.count()

print(f"Total documents (chunks) in Chroma: {total_docs}")

retriever = vectorstore.as_retriever()