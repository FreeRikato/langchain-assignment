"""
Day 1: LLM Fundamentals

This module introduces the basics of working with Large Language Models using LangChain:
- Setting up a ChatGroq LLM instance
- Creating prompt templates with ChatPromptTemplate
- Using the pipe operator (|) to build chains
- Invoking chains with parameters
"""

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,
    # Temperature controls randomness: 0 = deterministic, 1 = more creative
)

# Define a prompt template with system and human messages
# Placeholders like {topic} will be filled when we invoke the template
prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert content writer capable of adjusting your writing style perfectly.",
        ),
        (
            "human",
            "Write a short explanation about **{topic}**.\n"
            "Target Audience: {audience}\n"
            "Tone: {tone}",
        ),
    ]
)

# Create a chain by piping the prompt template to the LLM
# The pipe operator (|) chains components together
# When invoked, it passes the prompt to the LLM
chain = prompt_template | llm

# Invoke the chain with parameters
# The chain automatically fills the placeholders and sends to the LLM
response = chain.invoke(
    {
        "topic": "Photosynthesis",
        "audience": "5-year-old children",
        "tone": "magical and exciting",
    }
)

print(response.content)

# Reuse the same chain with different parameters
# Demonstrates the reusability of prompt templates
response_2 = chain.invoke(
    {
        "topic": "Quantum Computing",
        "audience": "PhD Physicists",
        "tone": "formal and concise",
    }
)
print(response_2.content)
