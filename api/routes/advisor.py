from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Any
from src.llm_advisor import generate_narrative
from src.restructuring_agent import propose_restructuring
from fastapi import Body
class RestructureRequest(BaseModel):
    borrower_data: Dict[str, Any]
    prediction_result: Dict[str, Any]

@router.post("/advisor/restructure")
def advisor_restructure(req: RestructureRequest = Body(...)):
    """
    Propose a restructuring pathway for Written Off cases.
    """
    if req.prediction_result.get("prediction") != 0:
        return {"message": "Restructuring only available for Written Off cases"}
    proposal = propose_restructuring(req.borrower_data, req.prediction_result)
    return proposal

router = APIRouter()

class ExplainRequest(BaseModel):
    borrower_data: Dict[str, Any]
    prediction_result: Dict[str, Any]

class ExplainResponse(BaseModel):
    narrative: str

class ChatRequest(BaseModel):
    message: str
    borrower_data: Dict[str, Any]
    prediction_result: Dict[str, Any]
    history: List[Dict[str, str]] = []

class ChatResponse(BaseModel):
    reply: str
    history: List[Dict[str, str]]

@router.post("/advisor/explain", response_model=ExplainResponse)
def advisor_explain(req: ExplainRequest):
    narrative = generate_narrative(req.prediction_result, req.borrower_data)
    return {"narrative": narrative}

@router.post("/advisor/chat", response_model=ChatResponse)
def advisor_chat(req: ChatRequest):
    from src.llm_advisor import LoanAdvisorChat
    chat_agent = LoanAdvisorChat(req.borrower_data, req.prediction_result)
    # Replay history
    for h in req.history:
        if h["role"] == "user":
            chat_agent.history.append({"role": "user", "content": h["content"]})
        elif h["role"] == "assistant":
            chat_agent.history.append({"role": "assistant", "content": h["content"]})
    reply = chat_agent.chat(req.message)
    # Return updated history
    return {"reply": reply, "history": chat_agent.history}
