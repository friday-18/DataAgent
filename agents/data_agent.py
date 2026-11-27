import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.llm_pick import pick_llm
from Models.schema import RouterSchema, DataAgentSchema
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from agents.etl_analyst import etl_analyst
from agents.sql_analyst import sql_analyst


llm = pick_llm("medium")
llm_router = llm.with_structured_output(RouterSchema)

# How many previous messages to pass down to the router and sub-agents
HISTORY_WINDOW = 6


def format_history(messages: list) -> str:
    """Turn the recent messages (excluding the latest one) into readable text."""
    recent = messages[-(HISTORY_WINDOW + 1):-1]
    if not recent:
        return "(no previous conversation)"
    lines = []
    for m in recent:
        role = "User" if m.type == "human" else "Assistant"
        lines.append(f"{role}: {m.content}")
    return "\n".join(lines)


# ---------------------------- DATA AGENT GRAPH ---------------------------- #

def router_node(state: DataAgentSchema) -> dict:

    message = state.messages[-1].content
    history = format_history(state.messages)

    prompt = f"""
    You are a routing agent for a Data Agent system.

    Your task is to classify the user's latest question into one of two categories.

    1. sql:
       Choose SQL when the user wants to retrieve, query, calculate,
       aggregate, count, filter, or analyse information stored in a database.

       Examples:
       - What is the total amount received through PayPal?
       - List all payment methods.
       - How many users are active?
       - Find the top 10 customers.

    2. etl:
       Choose ETL when the user wants to perform data engineering tasks
       such as extracting data from sources, transforming data,
       cleaning datasets, loading data, or building ETL pipelines.

       Examples:
       - Clean this dataset.
       - Transform CSV data.
       - Build an ETL pipeline.
       - Load data from an API into a database.

    Important:
    - Questions asking for information or calculations from an existing
      database must always be routed to SQL.
    - Do not classify a database query as ETL just because it involves
      data processing.
    - Short follow-ups (e.g. "and for PayPal?") usually continue the
      previous topic, so use the conversation history to decide.
    - Return only the appropriate category: sql or etl.

    Conversation history:
    {history}

    User's latest question: {message}
    """

    route_response_dict = llm_router.invoke(prompt).model_dump()

    return {
        "route_response": route_response_dict["answer"].lower().strip()
    }


def etl_node(state: DataAgentSchema) -> dict:

    # Pass recent history (including the latest message) to the ETL agent
    recent_messages = state.messages[-(HISTORY_WINDOW + 1):]
    history_for_etl = [
        HumanMessage(content=m.content) if m.type == "human" else AIMessage(content=m.content)
        for m in recent_messages
    ]

    response = etl_analyst.invoke(
        {"messages": history_for_etl},
        {"recursion_limit": 15},  # stops runaway tool loops
    )

    final_answer = response["messages"][-1].content

    return {
        "messages": [AIMessage(content=final_answer)]
    }


def sql_node(state: DataAgentSchema) -> dict:

    message = state.messages[-1].content

    response = sql_analyst.invoke({
        "user_question": message,
        "chat_history": format_history(state.messages),
    })

    final_answer = response["final_answer"]

    return {
        "messages": [AIMessage(content=final_answer)]
    }


def route_edge(state: DataAgentSchema) -> str:
    if state.route_response == "etl":
        return "etl_node"
    return "sql_node"  # default to SQL for anything unexpected


data_agent_graph = StateGraph(DataAgentSchema)

data_agent_graph.add_node("router_node", router_node)
data_agent_graph.add_node("etl_node", etl_node)
data_agent_graph.add_node("sql_node", sql_node)

data_agent_graph.add_edge(START, "router_node")
data_agent_graph.add_conditional_edges(
    "router_node", route_edge,
    {
        "sql_node": "sql_node",
        "etl_node": "etl_node",
    }
)
data_agent_graph.add_edge("sql_node", END)
data_agent_graph.add_edge("etl_node", END)

# In-memory checkpointer: remembers conversations per thread_id
# (lost on restart; swap for SqliteSaver / PostgresSaver to persist)
memory = MemorySaver()
data_agent = data_agent_graph.compile(checkpointer=memory)


if __name__ == "__main__":

    # Optional: save the graph diagram
    from IPython.display import Image
    img = Image(data_agent.get_graph().draw_mermaid_png())
    with open("data_agent_graph.png", "wb") as f:
        f.write(img.data)

    config = {"configurable": {"thread_id": "test-thread-1"}}

    # Turn 1
    r1 = data_agent.invoke(
        {"messages": [HumanMessage(content="For apple_pay, what was the total amount that we had to refund?")]},
        config,
    )
    print("Turn 1:", r1["messages"][-1].content)

    # Turn 2 - a follow-up that relies on memory
    r2 = data_agent.invoke(
        {"messages": [HumanMessage(content="And for PayPal?")]},
        config,
    )
    print("Turn 2:", r2["messages"][-1].content)

    print("\nTotal messages in thread:", len(r2["messages"]))

    # ---------- Inspect what's stored in memory ----------
    for snap in data_agent.get_state_history(config):
        print("----")
        for m in snap.values.get("messages", []):
            print(m.type, ":", m.content)

    