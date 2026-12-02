from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model


# For development and testing use free tier or ollama llms
# Because it can use too mach tokens and consumes your credits,
# this project uses £1 of my openai credits everytime I run tests

MODEL = "qwen3:8b" # ollama
# MODEL = "gemini-3.8-flash" # google-genai
# MODEL = "gpt-6.2-sol" # openai
# MODEL = "openai/gpt-oss-120b" # groq

llm = init_chat_model(model=MODEL, model_provider="ollama")


class GradeHallucination(BaseModel):
    """Binary score for hallucination present in generation answer."""

    binary_score: bool = Field(
        description="Answer is grounded in the facts, 'yes' or 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeHallucination)

system = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n
Give a binary score 'yes' or 'no'. 'Yes' means that the answer is grounded in / supported by the set of facts."""

hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}")
    ]
)

hallucination_grader: RunnableSequence = hallucination_prompt | structured_llm_grader