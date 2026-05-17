from fastapi import FastAPI

from app.agent import process_chat
from app.models import ChatRequest
from app.models import ChatResponse


app = FastAPI(
    title="SHL Assessment Recommender",
    version="2.0.0",
)


@app.get("/health")
def health():

    return {
        "status": "ok"
    }


@app.post(
    "/chat",
    response_model=ChatResponse,
)
def chat(request: ChatRequest):

    try:

        result = process_chat(request.messages)

        return ChatResponse(
            reply=result["reply"],
            recommendations=result["recommendations"],
            end_of_conversation=result[
                "end_of_conversation"
            ],
        )

    except Exception as e:

        return ChatResponse(
            reply=f"Internal processing error: {str(e)}",
            recommendations=[],
            end_of_conversation=False,
        )