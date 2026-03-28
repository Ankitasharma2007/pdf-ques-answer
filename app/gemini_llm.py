import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

# Configure Gemini
genai.configure(api_key=API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash-lite")


def generate_answer(question, docs):

    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
    Answer the question using ONLY the context below.

    If answer is not in context, say:
    "I don't know based on the documents."

    Context:
    {context}

    Question:
    {question}
    """

    response = model.generate_content(prompt)

    return response.text
