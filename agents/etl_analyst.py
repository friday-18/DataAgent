import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.llm_pick import pick_llm
from utils.etl_tools import ETLTools
from Models.schema import ETLAgentSchema
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langchain.tools import tool


def strip_code_fences(text: str) -> str:
    """Remove ```python ... ``` style fences if the model added them."""
    match = re.search(r"```(?:\w+)?\s*(.*?)```", text, re.S)
    return (match.group(1) if match else text).strip()


# ------------------------------------ AGENT TOOLS ------------------------------------ #

@tool
def extract_load_tool(url: str, output_folder: str, format: str) -> str:
    """
    Extracts data from an API (url) and saves it to output_folder.

    Args:
        url (str): The API endpoint from which to extract data.
        output_folder (str): The folder where the extracted data will be saved.
        format (str): The format in which to save the data (csv, json, parquet).

    Returns:
        str: A message indicating the success or failure of the operation.
    """
    etl_tools = ETLTools()
    try:
        return str(etl_tools.extract_load(url, output_folder, format))
    except Exception as e:
        return f"FAILED to extract data: {e}"


@tool
def transform_load_tool(input_file_path: str, output_folder: str, output_format: str, user_question: str) -> str:
    """
    Transforms the data in input_file_path according to user_question and saves
    the result to output_folder.

    Args:
        input_file_path (str): Path to the file containing the data to transform.
        output_folder (str): The folder where the transformed data will be saved.
        output_format (str): The format in which to save the data (csv, json, parquet).
        user_question (str): The transformation the user wants, in plain language.

    Returns:
        str: A message indicating the success or failure of the operation.
    """
    etl_tools = ETLTools()
    top_3_rows = etl_tools.transform_load_context(input_file_path)

    llm = pick_llm("medium")

    prompt = f"""
    You are a Python Data Analyst who uses Pandas.
    Write only Pandas code (no explanation, no comments) that:
    1. Reads the data from the file: {input_file_path}
    2. Applies the transformation the user asked for: {user_question}
    3. Saves the result into the folder: {output_folder}
       in {output_format} format (create the folder if it does not exist).

    Here are the first rows of the data, for context:
    {top_3_rows}
    """

    response = llm.invoke(prompt).content
    pandas_code = strip_code_fences(response)

    try:
        results = etl_tools.execute_code(pandas_code)
    except Exception as e:
        return f"FAILED to transform data.\n\nError: {e}\n\nCode attempted:\n{pandas_code}"

    return (
        f"Transformation finished. Output folder: {output_folder} ({output_format}).\n\n"
        f"Pandas code executed:\n{pandas_code}\n\n"
        f"Execution result:\n{results}"
    )


tools = [extract_load_tool, transform_load_tool]
tools_by_name = {t.name: t for t in tools}

llm = pick_llm("medium")
llm_bind = llm.bind_tools(tools)

SYSTEM_PROMPT = """
You are a Python Data Analyst with access to tools that can extract & load data
and transform & load data. Based on the conversation, perform the right ETL
operations for the user's latest request.

- If a tool result says FAILED, tell the user what went wrong; do not claim success.
- Once the operation is done, inform the user of the result and stop.
"""


# ---------------------------------------- AGENT GRAPH ---------------------------------------- #

def llm_node(state: ETLAgentSchema) -> dict:
    # Pass real message objects so the model sees proper tool calls/results
    response = llm_bind.invoke([SystemMessage(content=SYSTEM_PROMPT), *state.messages])
    # Return ONLY the new message; the reducer appends it
    return {"messages": [response]}


def tool_node(state: ETLAgentSchema) -> dict:
    results = []
    for call in state.messages[-1].tool_calls:
        observation = tools_by_name[call["name"]].invoke(call["args"])
        results.append(ToolMessage(content=str(observation), tool_call_id=call["id"]))
    return {"messages": results}


def is_tool_call(state: ETLAgentSchema) -> str:
    last = state.messages[-1]
    return "tool_node" if getattr(last, "tool_calls", None) else "end"


etl_analyst_graph = StateGraph(ETLAgentSchema)
etl_analyst_graph.add_node("llm_node", llm_node)
etl_analyst_graph.add_node("tool_node", tool_node)

etl_analyst_graph.add_edge(START, "llm_node")
etl_analyst_graph.add_conditional_edges(
    "llm_node", is_tool_call,
    {
        "tool_node": "tool_node",
        "end": END,
    }
)
etl_analyst_graph.add_edge("tool_node", "llm_node")

etl_analyst = etl_analyst_graph.compile()


if __name__ == "__main__":

    from IPython.display import Image
    img = Image(etl_analyst.get_graph().draw_mermaid_png())
    with open("etl_analyst_graph.png", "wb") as f:
        f.write(img.data)

    response = etl_analyst.invoke(
        {"messages": [HumanMessage(content="I want to extract the data from the API endpoint "
                                           "'https://pokeapi.co/api/v2/pokemon' and save it to "
                                           "data/extract folder in csv format")]},
        {"recursion_limit": 15},
    )

    for m in response["messages"]:
        print(f"[{m.type}] {m.content}\n")
