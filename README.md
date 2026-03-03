# Corrective RAG System

A LangGraph-based Corrective Retrieval-Augmented Generation (RAG) system that intelligently retrieves documents, grades their relevance, and performs web search when needed to provide accurate answers.

## Features

- **Document Retrieval**: Uses FAISS vector store with HuggingFace embeddings
- **Relevance Grading**: Automatically evaluates retrieved documents for relevance
- **Query Transformation**: Rewrites queries for better web search results
- **Web Search Integration**: Falls back to Tavily search when documents aren't relevant
- **LangSmith Tracing**: Full observability and debugging support
- **LangGraph Studio**: Visual graph debugging and testing

## Architecture

```
START → retrieve → grade_documents → [decision]
                                      ├─ if relevant: → generate → END
                                      └─ if not relevant: → transform_query → web_search → generate → END
```

## Prerequisites

- Python 3.12+
- API Keys:
  - LangChain API Key (for LangSmith tracing)
  - Groq API Key (for LLM)
  - Tavily API Key (for web search)

## Installation

1. Clone the repository:
```bash
cd "corrective RAG"
```

2. Install dependencies:
```bash
pip install -r req.txt
```

3. Configure environment variables:

Copy `.env.example` to `.env` and add your API keys:
```bash
cp .env.example .env
```

Then edit `.env` with your actual API keys:
```env
LANGCHAIN_API_KEY="your-langchain-api-key"
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_PROJECT=CorrectiveRAG-Agent-Project
TAVILY_API_KEY="your-tavily-api-key"
GROQ_API_KEY="your-groq-api-key"
```

**Get your API keys:**
- LangChain: https://smith.langchain.com (sign up for free)
- Tavily: https://tavily.com (sign up for free)
- Groq: https://console.groq.com (sign up for free)

## Usage

### 1. Create FAISS Vector Store

First, create the vector store from web documents:

```bash
python faissDB.py
```

This will:
- Load documents from specified URLs
- Split them into chunks
- Create embeddings using HuggingFace
- Save the FAISS index to `faiss_index/` directory

### 2. Run the RAG System

Execute the corrective RAG workflow:

```bash
python graph.py
```

This will process the default question "What is agent memory?" and display:
- Retrieved documents
- Relevance grades
- Decision logic
- Final generated answer

### 3. Use LangGraph Studio

For visual debugging and testing:

```bash
langgraph dev
```

Then open your browser to the displayed URL (typically http://localhost:8123) to:
- Visualize the graph structure
- Send test messages
- Debug execution flow
- View state at each step

## Project Structure

```
corrective RAG/
├── graph.py              # Main graph definition and workflow
├── graph_state.py        # State schema definition
├── RagNodes.py          # Node functions (retrieve, grade, generate, etc.)
├── faissDB.py           # Vector store creation script
├── langgraph.json       # LangGraph Studio configuration
├── .env                 # Environment variables (not in git)
├── req.txt              # Python dependencies
└── faiss_index/         # FAISS vector store (generated)
```

## Components

### Nodes

- **retrieve**: Fetches relevant documents from FAISS vector store
- **grade_documents**: Evaluates document relevance using LLM
- **transform_query**: Rewrites query for better web search
- **web_search**: Performs Tavily web search
- **generate**: Creates final answer using retrieved context

### Models

- **LLM**: Groq's llama-3.3-70b-versatile
- **Embeddings**: HuggingFace sentence-transformers/all-MiniLM-L6-v2

## Monitoring

View traces and analytics in LangSmith:
1. Go to https://smith.langchain.com
2. Navigate to your project: "CorrectiveRAG-Agent-Project"
3. View execution traces, timing, and costs

## Customization

### Change the Question

Edit `graph.py`:
```python
inputs = {"question": "Your question here"}
```

### Add More Documents

Edit `faissDB.py`:
```python
urls = [
    "https://your-url-1.com",
    "https://your-url-2.com",
]
```

### Adjust Retrieval Parameters

Edit `RagNodes.py`:
```python
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5},  # Number of documents
    search_type="similarity"
)
```

## Troubleshooting

### Tavily API Error
If you see `HTTPError: 400 Bad Request` for Tavily:
- Verify your API key is valid
- Check usage limits at https://tavily.com
- The system will continue with existing documents if web search fails

### LangGraph Studio Connection Issues
- Ensure no other process is using port 8123
- Clear cache: delete `.langgraph_api/` directory
- Restart with: `langgraph dev --allow-blocking`

### Import Errors
- Reinstall dependencies: `pip install -r req.txt --upgrade`
- Check Python version: `python --version` (should be 3.12+)

## License

MIT

## Contributing

Contributions welcome! Please open an issue or submit a pull request.
