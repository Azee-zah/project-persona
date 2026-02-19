from clean import CLEANED_DATA_STAGE
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
import os

# the engine imports---
from typing import Annotated, List, Optional, TypedDict, Literal
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma

# the graph imports---
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY not found in environment variables.")

def split_by_headings(text):
    sections = re.split(
        r"\n(?=[A-Z][A-Za-z\s]{3,}:)",
        text
    )
    return sections

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ".", " ", ""]
)

final_chunks = []

for doc in CLEANED_DATA_STAGE:
    sections = split_by_headings(doc["content"])

    for section in sections:
        docs = text_splitter.create_documents(
            texts = [section],
            metadatas=[{
                "source": doc["source"],
                "condition":doc.get("condition"),
                "doc_type": doc.get("doc_type")    
            }]
        )

        for i, d in enumerate(docs):
            final_chunks.append({
                "chunk_id": f"{d.metadata['source']}_chunk_{i}",
                "content": d.page_content,
                "metadata": d.metadata
            })
      

print(f"Number of chunks: {len(final_chunks)}")

# Initialize the embedding model
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=api_key)

DB_PATH = "vector_db"

# to prevent situations of line breaks
def normalize(text):
    return " ".join(text.split())

# to pick up the texts and the metadata

texts = [normalize(chunk['content']) for chunk in final_chunks]
metadatas = [chunk['metadata'] | {"chunk_id": chunk["chunk_id"]} for chunk in final_chunks]

vector_store = Chroma.from_texts(
    texts,
    embedding=embedding_model,
    metadatas=metadatas,
    persist_directory=DB_PATH,
    collection_name="medical_guidelines"
)

print("Vector store created successfully.")


# now we move to retrieval: we use the similarity score threshold, this is to control how it retrieves.

retriever = vector_store.as_retriever(
    search_type ="similarity_score_threshold",
    search_kwargs={"k": 3, "score_threshold": 0.45}
)

# let us test 

# query = "what are the implications of hypotension?"
# docs = vector_store.similarity_search(query)

# print(f"Top result found in: {docs[0].metadata['source']}")
# print("-" * 20)
# print(docs[0].page_content)

# the engine begins here -----

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages] # for the conversation history

    systolic: Optional[int]
    diastolic: Optional[int]
    total_cholesterol: Optional[int]
    hdl: Optional[int]
    ldl: Optional[int]

    # the classification
    condition: Optional[Literal["hypertension", "cholesterol"]]
    bp_classification: Optional[str]
    cholesterol_classification: Optional[str]
    is_emergency: bool

    # the retrieved content
    retrieved_content: List[dict]

    #final flag to end convo
    is_final: bool
    final_reason: Optional[Literal["answered", "emergency", "handoff"]]

print("AgentState defined successfully.")


initial_state: AgentState = {
    "messages": [],
    "systolic": None,
    "diastolic": None,
    "total_cholesterol": None,
    "ldl": None,
    "hdl": None,
    "classification": None,
    "is_emergency": False,
    "retrieved_content": [],
    "is_final": False,
    "final_reason": None
}

print("Initial state defined successfully.")

#pydantic models

class HealthMetrics(BaseModel):
    """This includes the health metrics we need to extract from the user's input and the the serach query"""
    systolic: Optional[int] = Field(None, description="top number of blood pressure")
    diastolic: Optional[int] = Field(None, description="the bottom number of blood pressure")
    total_cholesterol: Optional[int] = Field(None, description="Total cholesterol level")
    hdl: Optional[int] = Field(None, description="HDL cholesterol level")
    ldl: Optional[int] = Field(None, description="LDL cholesterol level")
    is_general_health_query: bool = Field(False, description="Whether the user's query is a general health question without specific metrics")
    search_query: str 

print("HealthMetrics model defined successfully.")

# initialize the LLM
llm = ChatOpenAI(model="gpt-5-nano", temperature=0)
s_llm = llm.with_structured_output(HealthMetrics)

# first node - the extraction node
def extractor(state: AgentState):
    """This analyzes the user's input and extracts the metrics into the state"""

  # get the latest user message
    user_input = state["messages"][-1].content

    system_prompt = """You are a medical intent classifier. Extract blood pressure values, cholesterol values or both from the user's input IF present. If user asks general health questions such as "what is hypotension", return is_general_health_query=True and create a search_query that describes the general health question. DO NOT interpret the values yet."""

    # invoke the s.LLM
    result = s_llm.invoke([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_input}])

    # update the state
    return {
        "systolic": result.systolic,
        "diastolic": result.diastolic,
        "total_cholesterol": result.total_cholesterol,
        "hdl": result.hdl,
        "ldl": result.ldl,
        "is_general_health_query": result.is_general_health_query,
        "classification": result.search_query
    }

print("Extractor node defined successfully.")

# 3 supporter nodes - no_metrics, emergency and retrieval nodes

def no_metrics_node(state: AgentState):
    """This is for when no metrics is found"""

    response = """I am here to help you understand your blood pressure and cholesterol levels!. Please provide your readings (for example: "my BP is 120/80 or my LDL is 130"). Once you provide this, I can share relevant guidelines and dietary tips!
    I can also help with the explanation on blood pressure or cholesterol general concepts"""

    return {
        "messages": [{"role": "assistant", "content": response}],
        "is_final": False
    }

print("No metrics node defined successfully.")

def router(state: AgentState):
    """This routes to the right node based on the metrics found and their classification"""

    if state.get("is_general_health_query"):
        return "retrieval"
    
    if state["classification"] == "hypertension":
        if state["systolic"] >= 180 or state["diastolic"] >= 120:
            return "emergency"
        else:
            return "retrieval"
    
    if state["classification"] == "cholesterol":
        if (state["total_cholesterol"] and state["total_cholesterol"] >= 240) or (state["ldl"] and state["ldl"] >= 190):
            return "emergency"
        else:
            return "retrieval"
    
    return "no_metrics"

def emergency_node(state: AgentState):
    """This is for when the metrics are in the emergency range"""

    response = """Based on the information you provided, your readings indicate a potentially serious health condition. I strongly recommend that you seek immediate medical attention. Please contact emergency services or go to the nearest emergency room right away."""

    return {
        "messages": [{"role": "assistant", "content": response}],
        "is_final": True,
        "final_reason": "emergency"
    }

def retrieval_node(state: AgentState):
    """This determines what to search for
    If it's a general health query, we use the classification from the extractor node, if it's not, we create a search query based on the metrics found"""

    query = state.get("classification") if state.get("is_general_health_query") else f"BP: {state['systolic']}/{state['diastolic']}, Cholesterol: Total {state['total_cholesterol']}, HDL {state['hdl']}, LDL {state['ldl']}"

    # we use the retriever to get the relevant content
    docs = vector_store.similarity_search(query, k=2)
    context = "\n\n".join([doc.page_content for doc in docs])
    return{
        "retrieved_content": [{"source": doc.metadata["source"], "content": doc.page_content} for doc in docs],
    }


def responder(state: AgentState):
    """This node generates the response to the user based on the retrieved content and the metrics"""

    prompt = f"""
    Using the following retrieved content from medical guidelines: {state['retrieved_content']}, and the user's health metrics (BP: {state['systolic']}/{state['diastolic']}, Cholesterol: Total {state['total_cholesterol']}, HDL {state['hdl']}, LDL {state['ldl']})

    Write an educational response to the user.
    1. NEVER say 'You have [disease]'
    2. Say 'According to guidelines, these values are categorized as ...'
    3. Include 2-3 dietary recommendations from the text if relevant.
    4. End with the disclaimer that you are an AI, not a doctor.
    """

    response = s_llm.invoke([{"role": "system", "content": prompt}])

    return {
        "messages": [{"role": "assistant", "content": response}],
        "is_final": True,
        "final_reason": "answered"
    }


# let us build the graph

builder = StateGraph(AgentState)

# the nodes
builder.add_node("extractor", extractor)
builder.add_node("no_metrics", no_metrics_node)
builder.add_node("emergency", emergency_node)
builder.add_node("retrieval", retrieval_node)
builder.add_node("responder", responder)

# the edges
builder.add_edge(START, "extractor")
builder.add_conditional_edges(
    "extractor",
    router,
    {
        "emergency": "emergency",
        "retrieval": "retrieval",
        "no_metrics": "no_metrics"
    }
)

builder.add_edge("retrieval", "responder")

builder.add_edge("emergency", END)
builder.add_edge("no_metrics", END)
builder.add_edge("responder", END)

# add memory and compile the graph
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

print("Agentic RAG system built successfully.")

