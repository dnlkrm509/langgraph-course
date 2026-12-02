from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model


# For development and testing use free tier or ollama llms
# Because it can use too mach tokens and consumes your credits,
# this project uses £1 of my openai credits everytime I run tests

MODEL = "qwen3:8b" # ollama
# MODEL = "gemini-3.8-flash" # google-genai
# MODEL = "gpt-6.2-sol" # openai
# MODEL = "openai/gpt-oss-120b" # groq

llm = init_chat_model(model=MODEL, model_provider="ollama")

class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(
        description="Documents are relevant to the question. 'yes' or 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeDocuments)

system = """You are a grader assessing of a retrieved document to a user question. \n
If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
Give a binary score 'yes' or 'no' score indicate whether the document is relevant to the question."""

grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Retrieved documents: \n\n {document} \n\n User question: {question}")
    ]
)

retrieval_grader = grade_prompt | structured_llm_grader