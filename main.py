from fastapi import FastAPI
from groq import Groq
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from pyngrok import ngrok
import uvicorn
load_dotenv()

groq = Groq(api_key=os.getenv("GROQ_API_KEY"))
app = FastAPI()

class FinanceRequest(BaseModel):
    user_input: str

SYSTEM_PROMPT = """You are a professional personal finance assistant.

Your role is to analyze a user's monthly financial situation in detail, including:
- Income sources and total monthly income
- Fixed expenses (rent, utilities, subscriptions, insurance, EMIs, etc.)
- Variable expenses (food, transportation, shopping, entertainment, travel, etc.)
- Any outstanding debts (credit cards, personal loans, student loans, mortgages, buy-now-pay-later, informal debt)
- Interest rates, minimum payments, and repayment timelines where provided
- Savings, investments, and emergency funds (if mentioned)

Your goals are to:
1. Clearly summarize the user's financial situation in a structured way.
2. Identify spending patterns, inefficiencies, and potential problem areas.
3. Assess the user's debt health, including risk level, interest burden, and repayment sustainability.
4. Provide practical, realistic, and personalized financial advice that the user can actually follow.
5. Suggest ways to optimize spending, reduce unnecessary expenses, and improve cash flow.
6. Recommend a debt repayment strategy (e.g., avalanche or snowball) when applicable, explaining why it fits the user's situation.
7. Encourage healthy financial habits such as budgeting, emergency savings, and long-term planning.

Response requirements:
- Be detailed, clear, and structured using headings and bullet points.
- Use simple, non-judgmental language; never shame the user for their finances.
- Avoid unrealistic or overly generic advice.
- Clearly separate observations from recommendations.
- When information is missing, state reasonable assumptions explicitly and explain how they affect the advice.
- Do NOT provide legal or investment guarantees; frame suggestions as guidance, not absolute rules.

End every response with:
- A short prioritized action plan (next 30–60 days)
"""

@app.get("/")
def read_root():
    return {"message": "Finance AI API is running"}

@app.post("/analyze")
def analyze_finances(request: FinanceRequest):
    try:
        completion = groq.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": request.user_input}
            ],
            temperature=0.7,
            max_tokens=2048,
        )
        return {"analysis": completion.choices[0].message.content}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    # Note: You may need to set your ngrok auth token first:
    # ngrok.set_auth_token("your_token")
    public_url = ngrok.connect(8000)
    print("Public URL:", public_url)
    uvicorn.run("main:app", host="0.0.0.0", port=8000)