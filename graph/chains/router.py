from typing import Literal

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

class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["vectorstore", "websearch"] = Field(
        ...,
        description="Given a user question choose to route it to web search or vectorstore"
    )

structured_llm_router = llm.with_structured_output(RouteQuery)

system = """You are an expert at routing a user question to a vectorstore or web search. 
The vectorstore contains documents related to agents, prompt engineering, and adversarial attacks. 
use the vectorstore for questions on these topics. For all else, use web-search"""

route_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "{question}")
    ]
)

question_router = route_prompt | structured_llm_router