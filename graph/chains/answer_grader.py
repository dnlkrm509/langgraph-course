from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableSequence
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

class GradeAnswer(BaseModel):
    binary_score: bool = Field(
        description="Answer addresses the question, 'yes' or 'no"
    )

structure_llm_grader = llm.with_structured_output(GradeAnswer)

system = """You are a grader assessing whether an answer addresses / resolves a question \n
Give a binary score 'yes' or 'no'. 'Yes' means that the answer resolves the question."""

answer_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}"),
    ]
)

answer_grader: RunnableSequence = answer_prompt | structure_llm_grader