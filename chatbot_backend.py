from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from dotenv import load_dotenv
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

class ChatbotState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]


llm = ChatGroq(model="openai/gpt-oss-20b")

def chat_node(state: ChatbotState):
    prompt = state['messages']
    response = llm.invoke(prompt)
    return {'messages': [response]}


checkpoint = MemorySaver()

graph = StateGraph(ChatbotState)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpoint)


# thread_id = '1'

# while True:

#     user_message = input("Type here: ")

#     print('user:', user_message)

#     if user_message.strip().lower() in ['exit', 'quit', 'bye']:
#         break

#     config = {'configurable': {'thread_id': thread_id}}

#     response = chatbot.invoke({'messages': [HumanMessage(content=user_message)]}, config=config)

#     print('Ai:', response['messages'][-1].content)
