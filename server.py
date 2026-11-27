from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

# Adjust this import to match where your data agent file lives
from agents.data_agent import data_agent

app = FastAPI()


class ChatRequest(BaseModel):
    message: str
    thread_id: str


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/chat")
def chat(req: ChatRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        result = data_agent.invoke({"messages": [HumanMessage(content=req.message)]}, config)
        return {
            "answer": result["messages"][-1].content,
            "route": result.get("route_response", ""),
        }
    except Exception as e:
        return {"answer": f"Something went wrong: {e}", "route": "error"}
