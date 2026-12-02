from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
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

# The RAG prompt from the LangChain Prompt Hub (rlm/rag-prompt), pasted as plain text.
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "human",
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer the question. "
            "If you don't know the answer, just say that you don't know. "
            "Use three sentences maximum and keep the answer concise. \n"
            "Question: {question} \nContext: {context} \nAnswer:"
        )
    ]
)

generation_chain = prompt | llm | StrOutputParser()