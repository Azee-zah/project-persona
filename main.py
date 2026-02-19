from chunk import graph
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List

app = FastAPI(title="Agent API", description="API for managing agents and their interactions")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# the request model
class ChatRequest(BaseModel):
    message: str
    history: List[str] = Field(default_factory=list)

# the end point
@app.post("/chat")
async def chat(request: ChatRequest):
    try:
        # history + new messages
        messages = request.history + [
            {"role": "user", "content": request.message}
        ]

        user_inputs = {"messages": messages}
         #invoke the agent with the user inputs
        response = graph.invoke(user_inputs)

        ai_message = response["messages"][-1]["content"]
        return {
            "response": ai_message
        }

    except Exception as e:
        return {"error": str(e)}