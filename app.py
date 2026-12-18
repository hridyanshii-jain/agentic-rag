from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
from typing import Sequence, Annotated, TypedDict
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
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

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------
# 1. Setup LLM & Tools
# ---------------------------------------------------------
# Groq Model setup
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3, api_key=os.getenv("GROQ_API_KEY"))

# Local Embeddings & Vector DB
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever()

# Tools Setup
retriever_tool = create_retriever_tool(
    retriever, 
    "search_pdf", 
    "Search for information in the uploaded PDF or Text document."
)

# Tavily Search API (Handle errors if key fails)
web_search_tool = TavilySearchResults(
    max_results=3, 
    name="web_search", 
    description="Search the internet for current events or general knowledge."
)

tools = [retriever_tool, web_search_tool]

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


# Node A: Agent (Decision Maker)
def agent(state):
    messages = state["messages"]
    
    system_prompt = """
    You are a helpful AI assistant. 
    IMPORTANT: If the user asks about current events, news, movies, or anything that happened after June 2024, you MUST use the 'web_search' tool. Do NOT answer from your own knowledge.
    """
    
    # Prompt ko messages ke saath jod do
    messages_with_prompt = [("system", system_prompt)] + messages
    
    llm_with_tools = llm.bind_tools(tools)
    response = llm_with_tools.invoke(messages_with_prompt)
    return {"messages": [response]}

# Node B: Grader (Checks if PDF data is relevant)
class GradeDocuments(BaseModel):
    binary_score: str = Field(description="Relevance score: 'yes' or 'no'")

def grade_documents(state):
    messages = state["messages"]
    question = messages[0].content
    docs = messages[-1].content
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a strict grader. Does this document contain information relevant to the user's question? Answer only 'yes' or 'no'."),
        ("human", "Document: \n\n {document} \n\n Question: {question}")
    ])
    
    structured_llm_grader = llm.with_structured_output(GradeDocuments)
    chain = prompt | structured_llm_grader
    score = chain.invoke({"question": question, "document": docs})
    
    if score.binary_score == "yes":
        return "generate"
    else:
        return "rewrite"

# Node C: Rewriter (Improves query if PDF data is bad)
def rewrite(state):
    messages = state["messages"]
    question = messages[0].content
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Look at the input and reason about the underlying semantic intent. Formulate an improved search query."),
        ("human", "Initial question: \n\n {question} \n\n Improved question:")
    ])
    chain = prompt | llm
    response = chain.invoke({"question": question})
    return {"messages": [response]}

# Node D: Generate (Final Answer Maker)
def generate(state):
    messages = state["messages"]
    question = messages[0].content
    last_message = messages[-1]
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a highly intelligent Agentic AI assistant.
        Use the provided context to answer the user's question.
        
        RULES:
        1. If the context contains web search results, summarize them nicely in natural language. Do not print raw JSON or tables.
        2. If the context is about the document, answer based on that.
        3. If you don't know the answer from the context, politely say you couldn't find it.
        4. Use Markdown formatting (like **bold** and bullet points) to make the answer look professional and easy to read."""),
        ("human", "Context: \n\n {context} \n\n Question: {question} \n\n Answer:")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"question": question, "context": last_message.content})
    return {"messages": [response]}


workflow = StateGraph(AgentState)

workflow.add_node("agent", agent)
workflow.add_node("retrieve", ToolNode(tools))
workflow.add_node("rewrite", rewrite)
workflow.add_node("generate", generate)

workflow.add_edge(START, "agent")

workflow.add_conditional_edges(
    "agent",
    tools_condition,
    {"tools": "retrieve", END: END}
)


def route_retrieval(state):
    messages = state["messages"]
    last_message = messages[-1]
    
    if hasattr(last_message, 'name') and last_message.name == 'web_search':
        return "generate" 
    
    return "grade_documents"

workflow.add_conditional_edges(
    "retrieve",
    route_retrieval,
    {
        "generate": "generate",
        "grade_documents": "grade_documents"
    }
)

workflow.add_node("grade_documents", lambda state: {})

workflow.add_conditional_edges(
    "grade_documents",
    grade_documents,
    {
        "generate": "generate",
        "rewrite": "rewrite"
    }
)

workflow.add_edge("rewrite", "agent")
workflow.add_edge("generate", END)

memory = MemorySaver()
graph = workflow.compile(checkpointer=memory)



@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['GET'])
def chat_page():
    return render_template('chat.html')

@app.route('/chat-api', methods=['POST'])
def chat_api():
    try:
        data = request.json
        user_message = data.get("message")
        
        import uuid
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}

        inputs = {"messages": [("user", user_message)]}
        
        final_answer = ""
        
        # Run the Graph
        for output in graph.stream(inputs, config=config):
            for key, value in output.items():
                if key == "generate":
                    final_answer = value["messages"][-1].content
                elif key == "agent" and not value["messages"][-1].tool_calls:
                    final_answer = value["messages"][-1].content

        if not final_answer:
             state = graph.get_state(config)
             final_answer = state.values["messages"][-1].content

        return jsonify({"response": final_answer})
        
    except Exception as e:
     
        print(f"\n--- BACKEND ERROR ---\n{str(e)}\n---------------------")
        
        error_msg = "I'm sorry, I encountered an issue while processing your request. This usually happens if the **Tavily Web Search API** limit is exhausted or there is a network issue. Please check your API keys or try asking something from the document."
        return jsonify({"response": error_msg})

if __name__ == '__main__':
    app.run(debug=True, port=5000)