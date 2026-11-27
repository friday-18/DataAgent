import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.llm_pick import pick_llm
from utils.database import DatabaseUtil
from Models.schema import AgentSchema, JudgeSchema
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END


def get_conn_details() -> dict:
    return {
        "host": os.environ['host'],
        "port": os.environ['port'],
        "user": os.environ['user'],
        "password": os.environ['password'],
        "dbname": os.environ['database'],
    }


def strip_code_fences(text: str) -> str:
    """Remove ```sql ... ``` style fences if the model added them."""
    match = re.search(r"```(?:\w+)?\s*(.*?)```", text, re.S)
    return (match.group(1) if match else text).strip()


# -------------------------------------- AI Agent Code --------------------------------------

def curate_ques(state: AgentSchema) -> dict:

    llm = pick_llm("low")

    prompt = f"""
    Rewrite the user's latest question into one clear, standalone database query request.

    Rules:
    1. Preserve the original meaning.
    2. If the latest question is a follow-up (e.g. "and for PayPal?"), use the
       conversation history to fill in what it refers to, so the rewritten
       question makes sense on its own.
    3. Do not provide multiple versions.
    4. Do not generate SQL queries.
    5. Do not provide explanations or follow-up questions.
    6. Return only the refined question.

    Conversation history:
    {state.chat_history or "(no previous conversation)"}

    User's latest question: {state.user_question}
    """

    response = llm.invoke(prompt).content.strip()

    return {
        "curated_ques": response,
        "messages": [HumanMessage(content=response)]
    }


def prompt_query_context(state: AgentSchema) -> dict:

    obj = DatabaseUtil(get_conn_details())
    schema_info = obj.schema_details("public")

    prompt = f"""
    You are an SQL analyst agent. Your task is to convert the user's natural language
    query into Postgres SQL query that can be executed on the database. You are provided
    with the user's query and the schema details of the database, including
    table names, column names, data types, and sample data for each table so that
    you can understand the structure of the database and generate an accurate SQL query.

    Unless user explicitly asks for specific number of rows, always limit the output to 10 rows.

    Note - Just generate the SQL query without any explanation or additional text because
    this query will be executed directly on the database. So, the output should be SQL
    ready to be executed without any modifications.

    User's Query: {state.curated_ques}

    Database Schema Details:
    {schema_info}
    """

    return {"prompt_query_context": prompt}


def generate_sql(state: AgentSchema) -> dict:

    llm = pick_llm("medium")
    raw = llm.invoke(state.prompt_query_context).content

    return {"generated_sql_query": strip_code_fences(raw)}


def is_safe_sql(state: AgentSchema) -> dict:

    llm = pick_llm("medium")
    llm_judge = llm.with_structured_output(JudgeSchema)

    prompt = f"""
    You are an SQL Judge for data security. Your task is to determine whether the SQL query is
    safe or not. The SQL query should only be used for data retrieval and should not modify the
    database in any way.

    The SQL query must not contain commands that modify the database, such as INSERT, UPDATE,
    DELETE, DROP, ALTER, TRUNCATE, CREATE, or any other commands that change the database
    structure or content.

    If the SQL query is safe, respond with 'Yes', otherwise respond with 'No'.
    Additionally, provide comments explaining your decision.

    Here's the SQL query to evaluate:
    {state.generated_sql_query}
    """

    response = llm_judge.invoke(prompt).model_dump()

    return {
        "is_safe": response["answer"],
        "comments": response["comments"]
    }


def canceled_sql(state: AgentSchema) -> dict:

    final_answer = (
        f"The generated SQL query was deemed unsafe to execute. "
        f"The reason provided by the judge is: {state.comments}. "
        f"Therefore, the SQL query will not be executed."
    )

    return {
        "final_answer": final_answer,
        "messages": [AIMessage(content=final_answer)]
    }


def execute_sql(state: AgentSchema) -> dict:

    obj = DatabaseUtil(get_conn_details())

    try:
        execution_result = obj.execute_sql(state.generated_sql_query)
    except Exception as e:
        execution_result = f"ERROR while executing query: {e}"

    return {"sql_query_execution_result": str(execution_result)}


def represent_final_answer(state: AgentSchema) -> dict:

    llm = pick_llm("low")

    prompt = f"""
    You are an SQL analyst agent. Your task is to provide a final answer to the user based on the
    execution result of the SQL query and the user's question. The final answer should be
    concise, clear, and directly address the user's query. Avoid including any SQL code or technical
    details in the final answer. The final answer should be in a user-friendly format that is easy to
    understand. If the execution result is empty, contains an error, or does not provide a clear answer
    to the user's question, explain this in the final answer.

    Here is the execution result: {state.sql_query_execution_result}

    Here is the user's original question: {state.user_question}
    Here is the clarified version of that question: {state.curated_ques}
    """

    llm_response = llm.invoke(prompt).content.strip()

    return {
        "final_answer": llm_response,
        "messages": [AIMessage(content=llm_response)]
    }


# ------------------------------------------- Graph Building -------------------------------------------

sql_agent_graph = StateGraph(AgentSchema)

sql_agent_graph.add_node("curate_ques", curate_ques)
sql_agent_graph.add_node("prompt_query_context", prompt_query_context)
sql_agent_graph.add_node("generate_sql", generate_sql)
sql_agent_graph.add_node("is_safe_sql", is_safe_sql)
sql_agent_graph.add_node("canceled_sql", canceled_sql)
sql_agent_graph.add_node("execute_sql", execute_sql)
sql_agent_graph.add_node("represent_final_answer", represent_final_answer)

sql_agent_graph.add_edge(START, "curate_ques")
sql_agent_graph.add_edge("curate_ques", "prompt_query_context")
sql_agent_graph.add_edge("prompt_query_context", "generate_sql")
sql_agent_graph.add_edge("generate_sql", "is_safe_sql")


def is_safe_sql_edge(state: AgentSchema) -> str:
    return "execute_sql" if state.is_safe.lower() == "yes" else "canceled_sql"


sql_agent_graph.add_conditional_edges(
    "is_safe_sql", is_safe_sql_edge,
    {
        "execute_sql": "execute_sql",
        "canceled_sql": "canceled_sql",
    }
)

sql_agent_graph.add_edge("canceled_sql", END)
sql_agent_graph.add_edge("execute_sql", "represent_final_answer")
sql_agent_graph.add_edge("represent_final_answer", END)

sql_analyst = sql_agent_graph.compile()


if __name__ == "__main__":

    from IPython.display import Image
    img = Image(sql_analyst.get_graph().draw_mermaid_png())
    with open("sql_analyst_graph.png", "wb") as f:
        f.write(img.data)

    # Thanks to schema defaults, only the question is required now
    response = sql_analyst.invoke({"user_question": "what is the total amount that we have from paypal ?"})

    print(response["final_answer"])
    print("********************************")
    print(response["generated_sql_query"])
    print("********************************")
    print(response["sql_query_execution_result"])
    print("********************************")
    print(response['messages'])  # Print the final output of the graph execution
