import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7
)

prompt_template = ChatPromptTemplate.from_messages([
    (
        "system", 
        "You are an expert content writer capable of adjusting your writing style perfectly."
    ),
    (
        "human", 
        "Write a short explanation about **{topic}**.\n"
        "Target Audience: {audience}\n"
        "Tone: {tone}"
    ),
])

formatted_prompt = prompt_template.invoke({
    "topic": "Photosynthesis", 
    "audience": "5-year-old children", 
    "tone": "magical and exciting"
})

print("--- Formatted Prompt Preview ---")
print(formatted_prompt.to_messages())
print("\n--- Model Output ---")

chain = prompt_template | llm

response = chain.invoke({
    "topic": "Photosynthesis", 
    "audience": "5-year-old children", 
    "tone": "magical and exciting"
})

print(response.content)

response_2 = chain.invoke({
    "topic": "Quantum Computing", 
    "audience": "PhD Physicists", 
    "tone": "formal and concise"
})
print(response_2.content)