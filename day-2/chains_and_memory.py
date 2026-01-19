import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import MessagesState
from typing import TypedDict
from langchain_core.messages import trim_messages, HumanMessage

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7
)

print("=" * 40)
print("DAY 2: Chains and Memory")
print("=" * 40)

# ========================================
# SECTION 1: Sequential Chain (Outline → Writer)
# ========================================
print("\n--- SECTION 1: Sequential Chain (Outline → Writer) ---")

class ContentState(TypedDict):
    topic: str
    outline: str
    article: str

def outline_generator(state: ContentState):
    print(f"Generating Outline for: {state['topic']}")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert content strategist."),
        ("human", "Create a short 3-bullet point outline for the topic: {topic}")
    ])
    chain = prompt | llm
    response = chain.invoke({"topic": state["topic"]})
    return {"outline": response.content}

def content_writer(state: ContentState):
    print("Writing Article based on outline...")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert writer."),
        ("human", "Write a short paragraph based strictly on this outline:\n\n{outline}")
    ])
    chain = prompt | llm
    response = chain.invoke({"outline": state["outline"]})
    return {"article": response.content}

builder = StateGraph(ContentState)
builder.add_node("planner", outline_generator)
builder.add_node("writer", content_writer)

builder.add_edge(START, "planner")
builder.add_edge("planner", "writer")
builder.add_edge("writer", END)

graph = builder.compile()

topic = "The benefits of waking up early"
result = graph.invoke({"topic": topic})  # type: ignore

print("\nGenerated Outline:")
print(result["outline"])
print("\nFinal Article:")
print(result["article"])

# ========================================
# SECTION 2: Chat Assistant with Buffer Memory
# ========================================
print("\n--- SECTION 2: Chat Assistant with Buffer Memory ---")

class ChatState(MessagesState):
    pass

def chatbot_node(state: ChatState):
    response = llm.invoke(state["messages"])
    return {"messages": response}

builder = StateGraph(ChatState)
builder.add_node("chatbot", chatbot_node)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

config: RunnableConfig = {"configurable": {"thread_id": "thread-1"}}  # type: ignore

print("Thread ID: thread-1")

print("\nTurn 1:")
print("User: Hi, my name is Alice.")
response_1 = graph.invoke(
    {"messages": [HumanMessage(content="Hi, my name is Alice.")]},
    config
)
print(f"Assistant: {response_1['messages'][-1].content}")

print("\nTurn 2:")
print("User: What is my name?")
response_2 = graph.invoke(
    {"messages": [HumanMessage(content="What is my name?")]},
    config
)
print(f"Assistant: {response_2['messages'][-1].content}")

# ========================================
# SECTION 3: Memory Experiment (No Memory)
# ========================================
print("\n--- SECTION 3: Memory Experiment (No Checkpointer) ---")

print("Creating a graph WITHOUT memory (no checkpointer)")

builder_no_memory = StateGraph(ChatState)
builder_no_memory.add_node("chatbot", chatbot_node)
builder_no_memory.add_edge(START, "chatbot")
builder_no_memory.add_edge("chatbot", END)

graph_no_memory = builder_no_memory.compile()

print("\nTurn 1:")
print("User: My name is Alice.")
response_3 = graph_no_memory.invoke(
    {"messages": [HumanMessage(content="My name is Alice.")]}
)
print(f"Assistant: {response_3['messages'][-1].content}")

print("\nTurn 2:")
print("User: What is my name?")
response_4 = graph_no_memory.invoke(
    {"messages": [HumanMessage(content="What is my name?")]}
)
print(f"Assistant: {response_4['messages'][-1].content}")
print("\nNote: The assistant doesn't remember the name because there's no memory!")

# ========================================
# SECTION 4: Debugging Context (trim_messages)
# ========================================
print("\n--- SECTION 4: Debugging Context (trim_messages) ---")

def smart_chatbot_node(state: ChatState):
    def simple_token_counter(messages):
        return sum(len(msg.content) for msg in messages)
    
    trimmed_messages = trim_messages(
        state["messages"],
        max_tokens=500,
        strategy="last",
        token_counter=simple_token_counter,
        start_on="human"
    )
    
    response = llm.invoke(trimmed_messages)
    return {"messages": response}

builder = StateGraph(ChatState)
builder.add_node("chatbot", smart_chatbot_node)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

config_long: RunnableConfig = {"configurable": {"thread_id": "long_convo"}}  # type: ignore

print("Simulating long conversation...")
inputs = [
    "I like apples.", "I like bananas.", "I like cherries.",
    "I like dates.", "I like elderberries."
]

for item in inputs:
    graph.invoke({"messages": [HumanMessage(content=item)]}, config_long)

print(f"\nTotal messages in conversation: {len(inputs) * 2}")
print(f"Trimming to max 500 characters (most recent messages)")

print("\nUser: What was the first fruit I mentioned?")
final_response = graph.invoke(
    {"messages": [HumanMessage(content="What was the first fruit I mentioned?")]},
    config_long
)
print(f"Assistant: {final_response['messages'][-1].content}")
print("\nNote: The assistant may not know the answer because the early messages (about apples) were trimmed!")

print("\n" + "=" * 40)
print("DAY 2 Assignment Complete!")
print("=" * 40)
