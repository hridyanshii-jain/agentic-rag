import os
from typing import Literal, Sequence, TypedDict, Annotated
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.tools import create_retriever_tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------
# 1. SETUP: LLM, Database aur Tools
# ---------------------------------------------------------

from langchain_groq import ChatGroq

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# Vector DB load karo (jo Step 4 mein banaya tha)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever()

# Tool 1: Local PDF Search
retriever_tool = create_retriever_tool(
    retriever,
    "search_pdf",
    "Search for information in the uploaded PDF document.",
)

# Tool 2: Web Search (Tavily)
web_search_tool = TavilySearchResults(max_results=3, name="web_search", description="Search the internet for current events or general knowledge.")

tools = [retriever_tool, web_search_tool]

# ---------------------------------------------------------
# 2. STATE: Agent ki Memory
# ---------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# ---------------------------------------------------------
# 3. NODES: Agent ke alag-alag steps
# ---------------------------------------------------------

# Node A: Agent (Decision maker)
def agent(state):
    
    messages = state["messages"]
    llm_with_tools = llm.bind_tools(tools)
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# Node B: Grader (Check karta hai ki document sahi hai ya nahi)
class GradeDocuments(BaseModel):
    binary_score: str = Field(description="Relevance score: 'yes' or 'no'")

def grade_documents(state):
    messages = state["messages"]
    question = messages[0].content
    docs = messages[-1].content
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a grader assessing relevance of a retrieved document to a user question. Give a binary score 'yes' or 'no'."),
        ("human", "Retrieved document: \n\n {document} \n\n User question: {question}")
    ])
    
    structured_llm_grader = llm.with_structured_output(GradeDocuments)
    chain = prompt | structured_llm_grader
    score = chain.invoke({"question": question, "document": docs})
    
    if score.binary_score == "yes":
        return "generate"
    else:
        return "rewrite"

# Node C: Rewriter (Agar document galat ho toh sawaal ko behtar banata hai)
def rewrite(state):
    messages = state["messages"]
    question = messages[0].content
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Look at the input and try to reason about the underlying semantic intent / meaning. Formulate an improved question."),
        ("human", "Here is the initial question: \n\n {question} \n Formulate an improved question.")
    ])
    chain = prompt | llm
    response = chain.invoke({"question": question})
    return {"messages": [response]}

# Node D: Generate (Final Answer)
def generate(state):
    messages = state["messages"]
    question = messages[0].content
    last_message = messages[-1]
    
    prompt = ChatPromptTemplate.from_messages([
        ("human", "You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. \nQuestion: {question} \nContext: {context} \nAnswer:")
    ])
    chain = prompt | llm
    response = chain.invoke({"question": question, "context": last_message.content})
    return {"messages": [response]}

# ---------------------------------------------------------
# 4. GRAPH BUILDING: Sabko jodna
# ---------------------------------------------------------
workflow = StateGraph(AgentState)

workflow.add_node("agent", agent)
workflow.add_node("retrieve", ToolNode(tools))
workflow.add_node("rewrite", rewrite)
workflow.add_node("generate", generate)

# Flow set karo
workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", tools_condition, {"tools": "retrieve", END: END})
workflow.add_conditional_edges("retrieve", grade_documents, {"generate": "generate", "rewrite": "rewrite"})
workflow.add_edge("rewrite", "agent") # Wapas agent ke paas bhejo
workflow.add_edge("generate", END)

# Memory add karo
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# ---------------------------------------------------------
# 5. TESTING (Isme sawaal poocho)
# ---------------------------------------------------------
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "user_1"}}
    
    print("\n--- Agentic RAG Started (Type 'exit' to quit) ---")
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == 'exit':
            break
            
        inputs = {"messages": [("user", user_input)]}
        
        # Agent ko chalayo
        for output in app.stream(inputs, config=config):
            for key, value in output.items():
                # Print karo kaunsa node chal raha hai
                print(f"[{key} node running...]")
        
        # Final answer nikalo
        final_state = app.get_state(config)
        print(f"\nAI: {final_state.values['messages'][-1].content}")