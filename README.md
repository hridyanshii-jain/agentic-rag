# Agentic RAG System 🤖🔍

An advanced Retrieval-Augmented Generation (RAG) system built using **LangGraph** and **LangChain**. Unlike traditional RAG, this system uses an agentic workflow to dynamically decide when to search local documents and when to query the live web, with a built-in self-correction loop.

## 🚀 Key Features
- **Multi-Tool Routing:** Dynamically chooses between local ChromaDB vector search and live web search (Tavily API).
- **Self-Correcting Loop:** Uses a Document Grader to check if retrieved documents are relevant. If not, a Query Rewriter improves the search query and retries.
- **Memory Management:** Maintains conversation history using LangGraph's MemorySaver.
- **Modern UI:** Flask-based web interface with Markdown rendering and typing animations.

## 🛠️ Tech Stack
- **AI & Orchestration:** LangGraph, LangChain, Groq API (Llama-3 / GPT-OSS)
- **Vector Database:** ChromaDB, HuggingFace Embeddings
- **Web Search:** Tavily API
- **Backend:** Flask, Python
- **Frontend:** HTML, CSS, JavaScript, Marked.js

## ⚙️ How to Run
1. Clone the repo and create a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Add your `.env` keys:
   ```env
   GROQ_API_KEY=your_groq_key
   TAVILY_API_KEY=your_tavily_key