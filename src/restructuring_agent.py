import os
import json
from typing import Dict, Any
import openai

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "anthropic/claude-3.5-haiku"

# Helper for OpenRouter API call
def call_openrouter(messages, temperature=0.2, max_tokens=512):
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

def get_rule_based_fallback(borrower_data: dict) -> dict:
    emp_type = borrower_data.get("Employment_Type", "Unemployed")
    base = {
        "borrower_type": emp_type,
        "risk_summary": "High risk of default. Manual fallback proposal.",
        "proposed_pathway": {
            "actor_1": {"role": "Borrower", "name": "Borrower", "action": "Engage with support"},
            "actor_2": {"role": "Partner", "name": "Partner", "action": "Facilitate restructuring"},
            "actor_3": {"role": "Bank", "name": "Bank", "action": "Approve and monitor"}
        },
        "repayment_structure": "Flexible repayment plan based on income and risk.",
        "risk_reduction": "Enhanced monitoring and support.",
        "rationale": "Rule-based fallback due to LLM failure.",
        "requires_approval": True
    }
    if emp_type == "Salaried":
        base["proposed_pathway"]["actor_1"]["action"] = "Enroll in employee credit counseling"
        base["proposed_pathway"]["actor_2"] = {"role": "Employer HR", "name": "Employer", "action": "Verify employment, support payroll deduction"}
        base["proposed_pathway"]["actor_3"] = {"role": "Bank", "name": "Bank", "action": "Restructure loan, monitor repayment"}
        base["repayment_structure"] = "Payroll-deducted, reduced EMI for 12 months."
        base["risk_reduction"] = "Employer verification, direct deduction."
        base["rationale"] = "Salaried fallback: employer involvement."
    elif emp_type == "Self-Employed":
        base["proposed_pathway"]["actor_1"]["action"] = "Join micro-enterprise support program"
        base["proposed_pathway"]["actor_2"] = {"role": "NGO Partner", "name": "NGO", "action": "Mentor, provide business support"}
        base["proposed_pathway"]["actor_3"] = {"role": "Bank", "name": "Bank", "action": "Offer flexible micro-loan restructuring"}
        base["repayment_structure"] = "Graduated payments, business mentoring."
        base["risk_reduction"] = "NGO oversight, business support."
        base["rationale"] = "Self-Employed fallback: micro-enterprise focus."
    elif emp_type == "Business":
        base["proposed_pathway"]["actor_1"]["action"] = "Engage SME supply chain finance"
        base["proposed_pathway"]["actor_2"] = {"role": "Supplier", "name": "Supplier", "action": "Guarantee part of receivables"}
        base["proposed_pathway"]["actor_3"] = {"role": "Bank", "name": "Bank", "action": "Provide supply chain loan restructuring"}
        base["repayment_structure"] = "Receivables-backed, staged repayment."
        base["risk_reduction"] = "Supplier guarantee, cash flow monitoring."
        base["rationale"] = "Business fallback: supply chain focus."
    elif emp_type == "Unemployed":
        base["proposed_pathway"]["actor_1"]["action"] = "Refer to social safety net"
        base["proposed_pathway"]["actor_2"] = {"role": "Govt Agency", "name": "Social Agency", "action": "Assess eligibility, provide support"}
        base["proposed_pathway"]["actor_3"] = {"role": "Bank", "name": "Bank", "action": "Pause collections, coordinate with agency"}
        base["repayment_structure"] = "Collections paused, social support assessment."
        base["risk_reduction"] = "Government support, hardship review."
        base["rationale"] = "Unemployed fallback: social safety net."
    return base

def propose_restructuring(borrower_data: dict, prediction_result: dict) -> dict:
    if prediction_result.get("prediction") != 0:
        return {"message": "Restructuring only available for Written Off cases"}
    emp_type = borrower_data.get("Employment_Type", "Unemployed")
    borrower_type_map = {
        "Salaried": "Employee Credit Restructuring",
        "Self-Employed": "Micro-Enterprise Support",
        "Business": "SME Supply Chain Finance",
        "Unemployed": "Social Safety Net Referral"
    }
    borrower_type = borrower_type_map.get(emp_type, "Other")
    # Compose LLM prompt
    system_prompt = (
        "You are a financial restructuring specialist. Given a borrower's profile and risk factors, propose a 3-actor structured finance pathway. "
        "Return ONLY valid JSON in the following format, no extra text: "
        '{"borrower_type": str, "risk_summary": str, "proposed_pathway": {"actor_1": {"role": str, "name": str, "action": str}, "actor_2": {"role": str, "name": str, "action": str}, "actor_3": {"role": str, "name": str, "action": str}}, "repayment_structure": str, "risk_reduction": str, "rationale": str, "requires_approval": true}'
    )
    user_message = (
        f"Borrower profile: {borrower_data}\n"
        f"Prediction: {prediction_result}\n"
        "Instruction: Propose a 3-actor structured finance pathway for this high-risk (Written Off) borrower."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]
    llm_response = call_openrouter(messages)
    if llm_response:
        try:
            # Try to parse as JSON
            parsed = json.loads(llm_response)
            # Ensure all required keys
            required_keys = ["borrower_type", "risk_summary", "proposed_pathway", "repayment_structure", "risk_reduction", "rationale", "requires_approval"]
            if all(k in parsed for k in required_keys):
                return parsed
        except Exception as e:
            print(f"[Restructuring] LLM JSON parse error: {e}")
    # Fallback
    return get_rule_based_fallback(borrower_data)
