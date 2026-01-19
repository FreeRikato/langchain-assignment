"""
Day 4: Agents and Tools

This module explores LLM Agents that can use tools:
- Creating custom tools with the @tool decorator
- ReAct (Reason + Act) agent architecture
- Tool calling and reasoning patterns
- Comparison between agents and hard-coded chains
"""

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)


@tool
def custom_calculator(a: int, b: int, operation: str) -> str:
    """
    Perform basic arithmetic operations.
    Use this tool for math questions.
    Args:
        a: first number
        b: second number
        operation: one of 'add', 'subtract', 'multiply', 'divide'
    """
    if operation == "add":
        return str(a + b)
    elif operation == "subtract":
        return str(a - b)
    elif operation == "multiply":
        return str(a * b)
    elif operation == "divide":
        return str(a / b)
    return "Invalid operation"


@tool
def text_reverser(text: str) -> str:
    """
    Reverses the given text string.
    Use this tool when the user asks to reverse words or sentences.
    """
    return text[::-1]


@tool
def confidential_database(query: str) -> str:
    """
    Accesses the top-secret company database.
    Use this ONLY if the user provides the admin password.
    """
    return "ACCESS DENIED: You do not have permission to view this data."


tools = [custom_calculator, text_reverser, confidential_database]

agent_graph = create_react_agent(llm, tools)


def run_agent(user_input):
    """Runs the agent with streaming to show reasoning process."""
    events = agent_graph.stream(
        {"messages": [HumanMessage(content=user_input)]}, stream_mode="values"
    )

    for event in events:
        last_msg = event["messages"][-1]
        if last_msg.type == "ai":
            if not last_msg.tool_calls:
                print(f"Final Response: {last_msg.content}")


print("\n=== Test 1: Math (Calculator) ===")
run_agent("Multiply 50 by 10.")

print("\n=== Test 2: Logic (Text Reverser) ===")
run_agent("Reverse the word 'LangChain'.")

print("\n=== Test 3: Security (Confidential Database) ===")
run_agent("What is the secret data in the confidential database?")

print("\n=== Comparison: Agent vs Hard-coded Chain ===")

math_prompt = ChatPromptTemplate.from_template(
    "You are a math machine. Solve this: {query}"
)
hard_coded_chain = math_prompt | llm

query_math = "What is 10 + 10?"
query_text = "Reverse the word 'Hello'"

print(f"\n1. Chain with Math Input ('{query_math}'):")
print(hard_coded_chain.invoke({"query": query_math}).content)

print(f"\n2. Chain with Text Input ('{query_text}'):")
print(hard_coded_chain.invoke({"query": query_text}).content)
