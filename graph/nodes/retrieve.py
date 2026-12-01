from typing import Any, Dict

import dotenv
from unstructured import documents

from graph.state import GraphState
from ingestion import retriever


def retrieve_node(state: GraphState) -> Dict[str, Any]:
    print("--Retrieve--")
    question = state["question"]

    documents = retriever.invoke(question)

    return  {"documents": documents, "question": question}