from dotenv import load_dotenv

load_dotenv()

from langgraph.graph import END, StateGraph
from graph.consts import RETRIEVE, GRADE_DOCUMENTS, WEBSEARCH, GENERATE
from graph.nodes import  retrieve, grade_documents, web_search, generate
from graph.state import GraphState




def decide_to_generate(state):
    print("--ACCESS GRADED DOCUMENTS--")

    if state["web_search"]:
        print(
            "--DECISION: NOT ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION, INCLUDE WEB SEARCH--"
        )
        return  WEBSEARCH
    else:
        print(
            "--DECISION: GENERATE THE ANSWER--"
        )
        return GENERATE


workflow = StateGraph(GraphState)

workflow.add_node(RETRIEVE, retrieve.retrieve_node)
workflow.add_node(GRADE_DOCUMENTS, grade_documents.grade_documents_node)
workflow.add_node(GENERATE, generate.generate_node)
workflow.add_node(WEBSEARCH, web_search.web_search)


workflow.set_entry_point(RETRIEVE)
workflow.add_edge(RETRIEVE, GRADE_DOCUMENTS)
workflow.add_conditional_edges(
    GRADE_DOCUMENTS,
    decide_to_generate,
    {
        GENERATE: GENERATE,
        WEBSEARCH: WEBSEARCH
    }
)
workflow.add_edge(WEBSEARCH, GENERATE)
workflow.add_edge(GENERATE, END)


app = workflow.compile()
app.get_graph().draw_mermaid_png(output_file_path="graph.png")