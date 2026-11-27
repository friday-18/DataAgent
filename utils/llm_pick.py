from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

def pick_llm(level: str):
    """
    Picks the appropriate LLM based on the level of the question.
    Args:
        level (str): The level of the question, can be "low", "medium", or "high".
    Returns:
        ChatOpenAI: The LLM instance to be used.
    """
    
    if level.lower() == "low":
        llm = ChatOpenAI(
            model_name="gpt-5-mini",
            temperature=0,
            reasoning_effort="low"
        )

    elif level.lower() == "medium":
        llm = ChatOpenAI(
            model_name="gpt-5.4-mini",
            temperature=0,
            reasoning_effort="none"
        )

    elif level.lower() == "high":
        llm = ChatOpenAI(
            model_name="gpt-5.4",
            temperature=0,
            reasoning_effort="none"
        )

    else:
        raise ValueError(f"Unsupported level: {level}")

    return llm


if __name__ == "__main__":
    llm_obj = pick_llm("low")  
    print(llm_obj.invoke("What's the capital of switzerland?"))