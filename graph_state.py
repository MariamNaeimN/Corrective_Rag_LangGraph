from typing import List, Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        messages: chat messages
        question: question (derived from messages)
        generation: LLM generation
        web_search: whether to add search
        documents: list of documents
    """
    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    generation: str
    web_search: str
    documents: List[str]