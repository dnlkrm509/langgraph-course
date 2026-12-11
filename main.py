from typing import Literal, TypedDict

import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, END, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict):
    input: str
    feedback: str

def step_1(state: State) -> None:
    print("Step 1")

def step_3(state: State) -> None:
    print("Step 3")

def interaction(state: State) -> Command[Literal["step_3", "__end__"]]:
    print("human-interaction")
    input = interrupt("Your Feedback:")
    if input == "approve":
        return Command(update={"feedback": input}, goto="step_3")
    else:
        return Command(update={"feedback": input}, goto=END)


builder = StateGraph(State)

builder.add_node("step_1", step_1)
builder.add_node("interaction", interaction)
builder.add_node("step_3", step_3)

builder.add_edge(START, "step_1")
builder.add_edge("step_1", "interaction")
builder.add_edge("step_3", END)

conn = sqlite3.connect(database="checkpoint_sqlite", check_same_thread=False)
memory = SqliteSaver(conn=conn)
graph = builder.compile(checkpointer=memory)

graph.get_graph().draw_mermaid_png(output_file_path="graph,png")


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "123"}}

    initial_input = {"input": "human_in_the_loop"}

    graph.invoke(initial_input, config)

    for event in graph.stream(initial_input, config, stream_mode="values"):
        print(event)

    state = graph.get_state(config)
    print(state.next)
    print(state.values)


    new_input = input(state.interrupts[0].value)

    graph.invoke(Command(resume=new_input), config)
    for event in graph.stream(Command(resume=new_input), config, stream_mode="values"):
        print(event)


    print("State History")
    for snapshot in graph.get_state_history(config):
        print(snapshot.next, snapshot.values)