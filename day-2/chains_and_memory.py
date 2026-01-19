"""
Day 2: Chains and Memory

This module explores advanced LangChain concepts for building workflows:
- StateGraph for defining multi-step workflows
- TypedDict for structured state management
- Nodes and edges for building sequential chains
- Memory/checkpointers for maintaining conversation state
- trim_messages for managing context window size
"""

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

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)


class ContentState(TypedDict):
    topic: str
    outline: str
    article: str


def outline_generator(state: ContentState):
    """Node function that generates an outline from the topic."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert content strategist."),
            ("human", "Create a short 3-bullet point outline for the topic: {topic}"),
        ]
    )
    chain = prompt | llm
    response = chain.invoke({"topic": state["topic"]})
    return {"outline": response.content}


def content_writer(state: ContentState):
    """Node function that writes content based on the outline."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert writer."),
            (
                "human",
                "Write a short paragraph based strictly on this outline:\n\n{outline}",
            ),
        ]
    )
    chain = prompt | llm
    response = chain.invoke({"outline": state["outline"]})
    return {"article": response.content}


# Build the graph: planner → writer
# START, END are special LangGraph constants for graph entry/exit points
builder = StateGraph(ContentState)
builder.add_node("planner", outline_generator)
builder.add_node("writer", content_writer)

builder.add_edge(START, "planner")
builder.add_edge("planner", "writer")
builder.add_edge("writer", END)

graph = builder.compile()

topic = "The benefits of waking up early"
result = graph.invoke({"topic": topic})  # type: ignore

print("Generated Outline:")
print(result["outline"])
print("\nFinal Article:")
print(result["article"])


class ChatState(MessagesState):
    pass


def chatbot_node(state: ChatState):
    """Simple chatbot that responds to messages in state."""
    response = llm.invoke(state["messages"])
    return {"messages": response}


builder = StateGraph(ChatState)
builder.add_node("chatbot", chatbot_node)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

memory = InMemorySaver()
graph = builder.compile(checkpointer=memory)

config: RunnableConfig = {"configurable": {"thread_id": "thread-1"}}  # type: ignore

response_1 = graph.invoke(
    {"messages": [HumanMessage(content="Hi, my name is Alice.")]}, config
)
print(f"Assistant (with memory): {response_1['messages'][-1].content}")

response_2 = graph.invoke(
    {"messages": [HumanMessage(content="What is my name?")]}, config
)
print(f"Assistant (with memory): {response_2['messages'][-1].content}")

builder_no_memory = StateGraph(ChatState)
builder_no_memory.add_node("chatbot", chatbot_node)
builder_no_memory.add_edge(START, "chatbot")
builder_no_memory.add_edge("chatbot", END)

graph_no_memory = builder_no_memory.compile()

response_3 = graph_no_memory.invoke(
    {"messages": [HumanMessage(content="My name is Alice.")]}
)
print(f"\nAssistant (without memory): {response_3['messages'][-1].content}")

response_4 = graph_no_memory.invoke(
    {"messages": [HumanMessage(content="What is my name?")]}
)
print(f"Assistant (without memory): {response_4['messages'][-1].content}")


def smart_chatbot_node(state: ChatState):
    """Chatbot that trims old messages to stay within context limits."""

    def simple_token_counter(messages):
        return sum(len(msg.content) for msg in messages)

    trimmed_messages = trim_messages(
        state["messages"],
        max_tokens=500,
        strategy="last",
        token_counter=simple_token_counter,
        start_on="human",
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

inputs = [
    "I like apples.",
    "I like bananas.",
    "I like cherries.",
    "I like dates.",
    "I like elderberries.",
]

for item in inputs:
    graph.invoke({"messages": [HumanMessage(content=item)]}, config_long)

final_response = graph.invoke(
    {"messages": [HumanMessage(content="What was the first fruit I mentioned?")]},
    config_long,
)
print(f"Assistant (with trimmed memory): {final_response['messages'][-1].content}")
