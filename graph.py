import os
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from graph_state import GraphState
from RagNodes import (
    retrieve,
    generate,
    grade_documents,
    transform_query,
    web_search,
    decide_to_generate,
    web_search_tool
)

# Load environment variables and configure LangSmith
load_dotenv()
os.environ["LANGCHAIN_TRACING_V2"] = "true"
langchain_api_key = os.getenv("LANGCHAIN_API_KEY")
if langchain_api_key:
    os.environ["LANGCHAIN_API_KEY"] = langchain_api_key
    
os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
langchain_project = os.getenv("LANGCHAIN_PROJECT", "RAG-Agent-Project")
os.environ["LANGCHAIN_PROJECT"] = langchain_project
# Build graph
workflow = StateGraph(GraphState)

# Define the nodes
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("transform_query", transform_query)
workflow.add_node("web_search_node", web_search)

# Build graph edges
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "transform_query": "transform_query",
        "generate": "generate",
    },
)
workflow.add_edge("transform_query", "web_search_node")
workflow.add_edge("web_search_node", "generate")
workflow.add_edge("generate", END)

# Compile
app = workflow.compile()

if __name__ == "__main__":
    print("\n" + "="*50)
    print("CORRECTIVE RAG SYSTEM - Connected to LangSmith")
    print("="*50 + "\n")
    
    # Print graph structure
    print("Graph Structure:")
    print("-" * 50)
    print("START → retrieve → grade_documents")
    print("grade_documents → [decision]")
    print("  ├─ if relevant: → generate → END")
    print("  └─ if not relevant: → transform_query → web_search → generate → END")
    print("-" * 50 + "\n")
    
    # Test question
    inputs = {"question": "What is agent memory?"}
    
    print(f"Question: {inputs['question']}\n")
    
    # Run the workflow
    for output in app.stream(inputs):
        for key, value in output.items():
            print(f"Node '{key}':")
        print("\n")
    
    # Final generation
    print("="*50)
    print("FINAL ANSWER:")
    print("="*50)
    print(value["generation"])
