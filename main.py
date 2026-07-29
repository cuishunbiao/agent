import logging
from typing import TypedDict

from fastapi import FastAPI, HTTPException
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)


class ChatResponse(BaseModel):
    answer: str


class GraphState(TypedDict, total=False):
    message: str
    normalized_message: str
    answer: str


async def preprocess_node(state: GraphState) -> dict[str, str]:
    """Normalize the user input before passing it to downstream nodes."""
    return {"normalized_message": state["message"].strip()}


async def generate_node(state: GraphState) -> dict[str, str]:
    """Replace this placeholder with an LLM, database, or external API call."""
    message = state["normalized_message"]
    return {"answer": f"LangGraph 收到消息：{message}"}


def build_graph():
    builder = StateGraph(GraphState)
    builder.add_node("preprocess", preprocess_node)
    builder.add_node("generate", generate_node)
    builder.add_edge(START, "preprocess")
    builder.add_edge("preprocess", "generate")
    builder.add_edge("generate", END)
    return builder.compile(name="fastapi-langgraph")


graph = build_graph()

app = FastAPI(
    title="FastAPI + LangGraph",
    version="0.1.0",
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    try:
        result = await graph.ainvoke({"message": request.message})
        return ChatResponse(answer=result["answer"])
    except Exception as exc:
        logger.exception("Graph execution failed")
        raise HTTPException(
            status_code=500,
            detail="Graph execution failed",
        ) from exc
