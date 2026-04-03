import os
import openai
from typing import Dict, List, Optional
from dotenv import load_dotenv
load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "anthropic/claude-3.5-haiku"

# Helper for OpenRouter API call
def call_openrouter(messages: List[Dict], temperature: float = 0.2, max_tokens: int = 512) -> Optional[str]:
    if not OPENROUTER_API_KEY:
        return None
    try:
        client = openai.OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL
        )
        response = client.chat.completions.create(
            model=OPENROUTER_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[OpenRouter] API error: {e}")
        return None

def generate_narrative(prediction_result: dict, borrower_data: dict) -> str:
    """
    Generate a plain-English explanation for a prediction using LLM.
    """
    shap_features = prediction_result.get("shap_top_features")
    pred_class = prediction_result.get("prediction")
    confidence = prediction_result.get("probability")
    class_map = {0: "Written Off", 1: "Partially Recovered", 2: "Fully Recovered"}
    class_label = class_map.get(pred_class, str(pred_class))
    
    # Compose system prompt
    system_prompt = (
        "You are an expert loan recovery advisor. Given a borrower's data, a model prediction, and the top SHAP features, "
        "explain in 3-4 sentences why this borrower received this outcome. Use clear, professional language suitable for a loan officer. "
        "Highlight the most influential features and their values."
    )
    # Compose user message
    user_message = (
        f"Prediction: {class_label} (Confidence: {confidence:.1%})\n"
        f"Top SHAP features: {shap_features}\n"
        f"Borrower data: {borrower_data}"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]
    reply = call_openrouter(messages)
    if reply:
        return reply
    else:
        return "AI explanation unavailable. Please check your OpenRouter API key or try again later."

class LoanAdvisorChat:
    def __init__(self, borrower_data: dict, prediction_result: dict):
        self.borrower_data = borrower_data
        self.prediction_result = prediction_result
        self.system_prompt = (
            "You are a helpful, expert loan recovery advisor. You have access to the full borrower profile, model prediction, and SHAP explanations. "
            "Answer questions, provide insights, and suggest strategies. Always reason from the provided data."
        )
        self.history = []  # List of {role, content}

    def chat(self, user_message: str) -> str:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Borrower data: {self.borrower_data}\nPrediction: {self.prediction_result}\n"}
        ]
        # Add chat history
        for h in self.history:
            messages.append(h)
        messages.append({"role": "user", "content": user_message})
        reply = call_openrouter(messages)
        if reply:
            self.history.append({"role": "user", "content": user_message})
            self.history.append({"role": "assistant", "content": reply})
            return reply
        else:
            return "AI chat unavailable. Please check your OpenRouter API key or try again later."

    def reset(self):
        self.history = []
