import os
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
    print(f"\nUser: {user_input}")
    print("Agent Reasoning:")
    
    events = agent_graph.stream(
        {"messages": [HumanMessage(content=user_input)]},
        stream_mode="values"
    )
    
    for event in events:
        last_msg = event["messages"][-1]
        if last_msg.type == "ai" and last_msg.tool_calls:
            print(f" -> Decided to call tool: {last_msg.tool_calls[0]['name']}")
        elif last_msg.type == "tool":
            print(f" -> Tool Output: {last_msg.content}")
        elif last_msg.type == "ai":
            print(f" -> Final Response: {last_msg.content}")

print("="*50)
print("TEST 1: Math (Should use calculator)")
print("="*50)
run_agent("Multiply 50 by 10.")

print("\n" + "="*50)
print("TEST 2: Logic (Should use text_reverser)")
print("="*50)
run_agent("Reverse the word 'LangChain'.")

print("\n" + "="*50)
print("TEST 3: Security (Should try tool, get denied)")
print("="*50)
run_agent("What is the secret data in the confidential database?")

print("\n" + "="*30)
print("COMPARISON: AGENT VS HARD-CODED CHAIN")
print("="*30)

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
