# ============================================================
# AGENTIC FINANCIAL RAG BACKEND
#
# Architecture:
#
# User
#   ↓
# CortexDB Recall
#   ↓
# Gemini 3.5 Flash-Lite
#   ↓
# Tool Calling
#   ├── RAG
#   │     ↓
#   │   Dense + BM25
#   │     ↓
#   │   RRF Top 10
#   │     ↓
#   │   Context Expansion
#   │     ↓
#   │   Jina Reranker
#   │     ↓
#   │   Top 5
#   │
#   ├── Stock Information
#   │
#   └── Web Search
#
#   ↓
# Final Answer
#   ↓
# CortexDB Capture
#
# IMPORTANT:
# - NO short-term memory
# - NO PostgreSQL memory
# - CortexDB = long-term memory
# - LangGraph state exists only for the current turn/tool loop
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

from __future__ import annotations

import os
import re
import pickle
import time
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import Annotated, TypedDict
from langgraph.checkpoint.postgres import PostgresSaver
import requests
import streamlit as st
import yfinance as yf
from uuid import uuid4
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage,HumanMessage,AIMessage,SystemMessage

from langchain_core.tools import tool

from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import START,END,StateGraph

from langgraph.graph.message import add_messages

from langgraph.prebuilt import ToolNode,tools_condition

from datetime import datetime
from tavily import TavilyClient

from cortexdb.v1 import V1Client


# ============================================================
# 2. ENVIRONMENT
# ============================================================

load_dotenv()
os.environ["PYTHONIOENCODING"] = "utf-8"

# ============================================================
# 3. API KEYS
# ============================================================
DATABASE_URL = os.getenv("DATABASE_URL") or st.secrets.get("DATABASE_URL")
DB_URI = DATABASE_URL
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
JINA_API_KEY = os.getenv("JINA_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

CORTEX_SESSION = os.getenv("CORTEX_SESSION")
CORTEX_ACTOR = os.getenv("CORTEX_ACTOR")
CORTEX_SCOPE = os.getenv("CORTEX_SCOPE")


if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found.")

if not JINA_API_KEY:
    raise ValueError("JINA_API_KEY not found.")

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY not found.")

if not CORTEX_SESSION:
    raise ValueError("CORTEX_SESSION not found.")

if not CORTEX_ACTOR:
    raise ValueError("CORTEX_ACTOR not found.")

if not CORTEX_SCOPE:
    raise ValueError("CORTEX_SCOPE not found.")


# ============================================================
# 4. PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
BM25_PATH = PROJECT_DIR / "indexes" / "bm25_index.pkl"
CHROMA_PATH = os.getenv("CHROMA_PATH")

COLLECTION_NAME = "varsity_qwen"

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"


# ============================================================
# 5. GEMINI MODEL
# ============================================================

MODEL_NAME = "gemini-3.5-flash-lite"


model = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    google_api_key=GEMINI_API_KEY,
    max_tokens=2048,
)


# ============================================================
# 6–7. OPTIONAL QWEN EMBEDDINGS AND CHROMA
# ============================================================

vectorstore = None
if CHROMA_PATH:
    chroma_dir = PROJECT_DIR / CHROMA_PATH
    if not (chroma_dir / "chroma.sqlite3").is_file():
        raise FileNotFoundError(f"CHROMA_PATH does not contain a Chroma database: {chroma_dir}")

    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    print("Loading Qwen embeddings and Chroma...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(chroma_dir),
        embedding_function=embeddings,
    )
    print("Chroma loaded.")


# ============================================================
# 8. BM25
# ============================================================

print("Loading BM25 index...")

with BM25_PATH.open("rb") as f:
    bm25_data = pickle.load(f)

bm25 = bm25_data["bm25"]

bm25_documents = bm25_data["documents"]

bm25_ids = bm25_data["document_ids"]

bm25_metadata = bm25_data["metadata"]

print(
    f"BM25 loaded: {len(bm25_documents)} documents"
)


# ============================================================
# 9. ALL DOCUMENTS
# ============================================================

all_documents = []

for i in range(len(bm25_documents)):

    all_documents.append(
        {
            "chunk_id": bm25_ids[i],
            "content": bm25_documents[i],
            "metadata": bm25_metadata[i],
        }
    )


# ============================================================
# 10. TOKENIZER FOR BM25
# ============================================================

def tokenize(text: str):

    return re.findall(
        r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*",
        text.lower(),
    )


# ============================================================
# 11. HYBRID SEARCH
#
# Dense + BM25 → RRF
# ============================================================

def hybrid_search(
    query: str,
    dense_k: int = 10,
    bm25_k: int = 10,
    final_k: int = 10,
    rrf_k: int = 60,
):

    # --------------------------------------------------------
    # Dense retrieval
    # --------------------------------------------------------

    dense_results = (
        vectorstore.similarity_search(query, k=dense_k)
        if vectorstore is not None
        else []
    )


    # --------------------------------------------------------
    # BM25 retrieval
    # --------------------------------------------------------

    scores = bm25.get_scores(
        tokenize(query)
    )

    bm25_indices = scores.argsort()[::-1][
        :bm25_k
    ]


    # --------------------------------------------------------
    # RRF
    # --------------------------------------------------------

    rrf_scores = {}
    data = {}


    # --------------------------------------------------------
    # Dense ranks
    # --------------------------------------------------------

    for rank, doc in enumerate(
        dense_results,
        start=1,
    ):

        cid = doc.metadata.get(
            "chunk_id"
        )

        if not cid:
            continue

        rrf_scores[cid] = (
            1 / (rrf_k + rank)
        )

        data[cid] = {
            "chunk_id": cid,
            "content": doc.page_content,
            "metadata": doc.metadata,
            "dense_rank": rank,
            "bm25_rank": None,
        }


    # --------------------------------------------------------
    # BM25 ranks
    # --------------------------------------------------------

    for rank, idx in enumerate(
        bm25_indices,
        start=1,
    ):

        cid = bm25_ids[idx]

        rrf_scores[cid] = (
            rrf_scores.get(cid, 0)
            +
            1 / (rrf_k + rank)
        )


        if cid in data:

            data[cid]["bm25_rank"] = rank

        else:

            data[cid] = {
                "chunk_id": cid,
                "content": bm25_documents[idx],
                "metadata": bm25_metadata[idx],
                "dense_rank": None,
                "bm25_rank": rank,
            }


    # --------------------------------------------------------
    # Final RRF ranking
    # --------------------------------------------------------

    ranked = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True,
    )
    results = []


    for cid in ranked[:final_k]:

        item = data[cid].copy()

        item["rrf_score"] = (
            rrf_scores[cid]
        )

        results.append(item)


    return results


# ============================================================
# 12. CONTEXT EXPANSION
#
# previous + current + next
#
# They remain separate candidates.
# We do NOT merge them into one chunk.
# ============================================================

def expand_context(
    rrf_results,
    all_documents,
):

    # --------------------------------------------------------
    # Build lookup:
    #
    # (module_id, chunk_index) → document
    # --------------------------------------------------------

    lookup = {}


    for doc in all_documents:

        metadata = doc["metadata"]

        module_id = metadata.get(
            "module_id"
        )

        chunk_index = metadata.get(
            "chunk_index"
        )


        if (
            module_id is not None
            and chunk_index is not None
        ):

            lookup[
                (
                    module_id,
                    int(chunk_index),
                )
            ] = doc


    # --------------------------------------------------------
    # Original RRF IDs
    # --------------------------------------------------------

    original_ids = {
        r["chunk_id"]
        for r in rrf_results
    }


    expanded = {}


    # --------------------------------------------------------
    # Expand every RRF result
    # --------------------------------------------------------

    for result in rrf_results:

        metadata = result["metadata"]

        module_id = metadata.get(
            "module_id"
        )

        chunk_index = metadata.get(
            "chunk_index"
        )


        if (
            module_id is None
            or chunk_index is None
        ):
            continue


        chunk_index = int(
            chunk_index
        )


        # Previous / current / next
        for idx in [
            chunk_index - 1,
            chunk_index,
            chunk_index + 1,
        ]:

            candidate = lookup.get(
                (
                    module_id,
                    idx,
                )
            )


            if candidate is None:
                continue


            cid = candidate["chunk_id"]


            # Deduplicate
            if cid not in expanded:

                item = candidate.copy()

                item["from_rrf"] = (
                    cid in original_ids
                )

                expanded[cid] = item


    return list(
        expanded.values()
    )


# ============================================================
# 13. JINA RERANKER
# ============================================================

def jina_rerank(
    query: str,
    candidates: list,
    top_k: int = 5,
):

    if not candidates:
        return []


    documents = [
        candidate["content"]
        for candidate in candidates
    ]


    payload = {

        "model":
            "jina-reranker-v3.5",

        "query":
            query,

        "documents":
            documents,

        "top_n":
            top_k,

        "return_documents":
            False,
    }


    start = time.time()


    response = requests.post(

        "https://api.jina.ai/v1/rerank",

        headers={
            "Authorization":
                f"Bearer {JINA_API_KEY}",

            "Content-Type":
                "application/json",
        },

        json=payload,

        timeout=60,
    )


    response.raise_for_status()


    result = response.json()


    elapsed = (
        time.time() - start
    )


    reranked = []


    for rank, item in enumerate(
        result["results"],
        start=1,
    ):

        original_index = item[
            "index"
        ]


        candidate = candidates[
            original_index
        ].copy()


        candidate[
            "reranker_score"
        ] = item[
            "relevance_score"
        ]


        candidate[
            "reranker_rank"
        ] = rank


        reranked.append(
            candidate
        )


    print(
        f"Jina reranking time: "
        f"{elapsed:.2f}s"
    )


    return reranked


# ============================================================
# 14. COMPLETE RAG RETRIEVAL PIPELINE
#
# Dense + BM25
#      ↓
# RRF Top 10
#      ↓
# Context Expansion
#      ↓
# Jina
#      ↓
# Top 5
# ============================================================

def retrieve_documents(
    query: str,
):

    # --------------------------------------------------------
    # Step 1: Hybrid retrieval
    # --------------------------------------------------------

    rrf_results = hybrid_search(
        query=query,
        dense_k=10,
        bm25_k=10,
        final_k=10,
        rrf_k=60,
    )


    print(
        f"\nRRF candidates: "
        f"{len(rrf_results)}"
    )


    # --------------------------------------------------------
    # Step 2: Context expansion
    # --------------------------------------------------------

    expanded_results = expand_context(
        rrf_results,
        all_documents,
    )


    print(
        f"Expanded candidates: "
        f"{len(expanded_results)}"
    )


    # --------------------------------------------------------
    # Step 3: Jina reranking
    # --------------------------------------------------------

    reranked_results = jina_rerank(
        query=query,
        candidates=expanded_results,
        top_k=5,
    )


    print(
        f"Final retrieved chunks: "
        f"{len(reranked_results)}"
    )


    return reranked_results


# ============================================================
# 15. RAG TOOL
# ============================================================

@tool
def rag_tool(query: str) -> dict:
    """
    Use this tool for conceptual or educational finance questions.

    Examples:
    - What is a stock market?
    - What is an IPO?
    - Explain a balance sheet.
    - What is a stock split?
    - What is technical analysis?

    Do NOT use this tool for:
    - live stock prices
    - current market data
    - recent news
    """

    try:

        results = retrieve_documents(
            query
        )


        if not results:

            return {
                "status":
                    "NO_RESULTS",

                "message":
                    "No relevant information "
                    "was found in the Zerodha "
                    "Varsity knowledge base.",

                "context": [],
            }


        formatted_chunks = []


        for rank, result in enumerate(
            results,
            start=1,
        ):

            metadata = result.get(
                "metadata",
                {},
            )


            module_id = metadata.get(
                "module_id",
                "unknown",
            )

            chunk_id = result.get(
                "chunk_id",
                "unknown",
            )


            formatted_chunks.append(

                f"""
--- Retrieved Chunk {rank} ---
Chunk ID: {chunk_id}
Module: {module_id}
Reranker Score: {result.get("reranker_score", 0):.4f}

{result["content"]}
"""
            )


        context = "\n".join(formatted_chunks)

        return {"status": "SUCCESS","query": query, "context": context, "num_chunks":len(results)}


    except Exception as e:

        print(
            f"RAG retrieval error: "
            f"{repr(e)}"
        )


        return {"status":"ERROR","message":str(e), "context":[] }


# ============================================================
# 16. STOCK INFORMATION TOOL
# ============================================================

@tool
def get_stock_info(
    ticker: str,
) -> dict:
    """
    Use this tool for live/recent stock data: price, P/E ratio, market cap,
        52-week high/low, day high/low, dividends.
        Good examples:
          - "What is TCS stock price today?"
          - "Reliance Industries market cap"
          - "Apple P/E ratio"
          - "Infosys 52-week high"
    """

    try:

        stock = yf.Ticker(ticker)
        info = stock.info
        return {

            "ticker":ticker,

            "company_name":
                info.get("longName"),

            "current_price":
                info.get("currentPrice") or info.get("regularMarketPrice"),

            "currency":info.get("currency"),

            "market_cap":
                info.get("marketCap"),

            "pe_ratio":info.get("trailingPE"),

            "52_week_high":
                info.get(
                    "fiftyTwoWeekHigh"
                ),

            "52_week_low":
                info.get(
                    "fiftyTwoWeekLow"
                ),

            "day_high":
                info.get(
                    "dayHigh"
                ),

            "day_low":
                info.get(
                    "dayLow"
                ),

            "volume":
                info.get(
                    "volume"
                ),
        }


    except Exception as e:

        return {

            "error":
                str(e),

            "ticker":
                ticker,
        }


# ============================================================
# 17. WEB SEARCH TOOL
# ============================================================

TODAY = datetime.now().strftime("%B %d, %Y")


@tool
def web_search(query: str) -> str:
    """
        Use this tool for recent news, latest events, current market updates,
        recent company announcements, or any information that needs the internet, todays date is { TODAY}.
    """

    try:

        # ----------------------------------------------------
        # Make sure current year is included.
        # ----------------------------------------------------

        if "2026" not in query:

            query = (
                f"{query} 2026"
            )


        client = TavilyClient(api_key=TAVILY_API_KEY)


        response = client.search(
            query=query,
            search_depth="basic",
            max_results=3,
            include_answer=True,
        )


        formatted = []
        if response.get("answer"):
            formatted.append(

                "Quick Summary: "
                +
                response[
                    "answer"
                ]
            )


        for r in response.get(
            "results",
            [],
        ):

            content_preview = (
                r.get(
                    "content",
                    "",
                )[:500]
            )


            formatted.append(

                f"""
Title: {r.get("title", "N/A")}

Summary: {content_preview}

Source: {r.get("url", "N/A")}
"""
            )


        if not formatted:
            return (
                "No search results "
                "found."
            )


        return "\n\n---\n\n".join(
            formatted
        )


    except Exception as e:

        return (
            f"Search failed: "
            f"{str(e)}"
        )


# ============================================================
# 18. TOOLS
# ============================================================

tools = [rag_tool, get_stock_info, web_search]


# ============================================================
# 19. GEMINI WITH TOOLS
# ============================================================

llm_with_tools = model.bind_tools(tools)


# ============================================================
# 20. SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are an agentic financial assistant
for Indian and global financial markets.

Today's date is {TODAY}.

You have three tools:

1. rag_tool
   Use for finance concepts, definitions,
   educational explanations and Zerodha Varsity
   knowledge.

2. get_stock_info
   Use for current/recent stock information such as:
   price, P/E, market cap, 52-week high/low,
   day high/low and volume.

3. web_search
   Use for recent news, current events,
   company announcements and information requiring
   the internet.

IMPORTANT ROUTING RULES:

- Finance concepts MUST use rag_tool.
- Live stock information MUST use get_stock_info.
- Recent news MUST use web_search.
- Do not answer a finance concept from your own
  internal knowledge when rag_tool is appropriate.

RAG RULE:

When answering from rag_tool, use only the
retrieved knowledge-base context.

If the retrieved context does not contain enough
information, clearly say that the knowledge base
does not contain enough information.

MEMORY RULE:

You may receive recalled long-term memory from
CortexDB.

Use it only when it directly helps answer the
current question or personalize the response.

Do not reveal internal memory implementation.

TOOL RULES:

- Never expose raw tool output.
- Interpret tool results and answer naturally.
- If a tool fails, clearly explain that the requested
  information could not be retrieved.
- Do not fabricate missing information.

WEB SEARCH:

For web searches, always include the current year
2026 in the search query.

ANSWER STYLE:

- Be concise.
- Use simple markdown.
- Use bullets and numbered lists when useful.
- Avoid unnecessary technical explanation.
- Do not use LaTeX.
- Explain financial concepts clearly.

FINANCIAL ADVICE:

If the user asks whether they should buy, sell,
hold or invest in a specific asset, clearly state
that the response is educational information and
not personalized financial advice.

At the end of every answer include:

would you like to ask :
1. [relevant follow-up question]
2. [relevant follow-up question]
3. [relevant follow-up question]

Source : [mention the source,module no and tool used]
"""


# ============================================================
# 21. LANGGRAPH STATE
#
# NO SHORT-TERM MEMORY.
#
# State exists only during one invocation.
# ============================================================

class ChatState(TypedDict):

    messages: Annotated[
        list[BaseMessage],
        add_messages,
    ]


# ============================================================
# 22. CORTEXDB CLIENT
# ============================================================

print(
    "Connecting to CortexDB..."
)


def create_cortex_client():

    # r = requests.get(

    #     "https://cortexdb.ai/api/cortex-token",

    #     cookies={
    #         "cortex_session":
    #             CORTEX_SESSION
    #     },

    #     timeout=30,
    # )
    # r.raise_for_status()
    # token_data = r.json()
    return V1Client(
        api_url="https://api-v1.cortexdb.ai",
        actor=CORTEX_ACTOR,
        bearer=os.environ["CORTEXDB_TOKEN"],
    )


client = create_cortex_client()


print(
    "CortexDB connected."
)


# ============================================================
# 23. CORTEXDB RECALL
# ============================================================

def recall_memory(state: ChatState) -> dict:
    # --------------------------------------------------------
    # Find latest user message
    # --------------------------------------------------------
    last_user = next((m.content for m in reversed(state["messages"]) if isinstance(m,HumanMessage)),None)

    if not last_user:
        return {}
    try:
        print("\n[CortexDB] Recalling memory...")

        pack = client.recall(
            scope=CORTEX_SCOPE,
            view="holistic",
            query=last_user,
            include=[
                "events",
                "beliefs",
                "facts",
                "episodes",
                "understanding",
            ],
            budgets={"max_tokens":500},
        )
        context = pack.get(
            "context_block"
        )
        print(
            "context_block exists:",
            "context_block" in pack,
        )


        # print(
        #     "context_block length:",
        #     len(context)
        #     if context
        #     else 0,
        # )


        if context:

            return {

                "messages": [

                    SystemMessage(

                        content=
                        f"""
--- CORTEXDB LONG-TERM MEMORY ---

Use this recalled memory only when
it directly helps answer or personalize
the user's current request.

Do not mention that you received this
memory unless explicitly asked.

{context}

--- END CORTEXDB MEMORY ---
"""
                    )

                ]

            }


    except Exception as e:

        # ----------------------------------------------------
        # Memory failure should NOT kill chatbot.
        # ----------------------------------------------------

        print(
            "[CortexDB] Recall failed:",
            repr(e),
        )


    return {}


# ============================================================
# 24. CORTEXDB CAPTURE
# ============================================================


def capture_memory(state: ChatState) -> dict:
    # --------------------------------------------------------
    # Find latest real user message.
    #
    # Ignore CortexDB recall messages.
    # --------------------------------------------------------

    last_user = next(
        (
            m
            for m in reversed(state["messages"])
            if isinstance(m, HumanMessage)
            and not m.content.startswith("<recall>")
        ),
        None,)


    # --------------------------------------------------------
    # Find latest AI response.
    # --------------------------------------------------------

    last_ai = next((m for m in reversed(state["messages"])if isinstance(m,AIMessage,) ),None)


    now = datetime.now(timezone.utc).isoformat()


    try:

        # ----------------------------------------------------
        # Store user message
        # ----------------------------------------------------

        if last_user:

            client.experience(

                scope=CORTEX_SCOPE,

                text=last_user.content,

                role="user",

                observed_at=now,

                idempotency_key=f"a-{uuid4()}",
            )


            print(
                "[CortexDB] User message captured."
            )


        # ----------------------------------------------------
        # Store final AI response
        # ----------------------------------------------------
        def extract_text(content) -> str:
            if isinstance(content, str):
                return content

            if isinstance(content, list):
                text_parts = []

                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            text_parts.append(
                                block.get("text", "")
                            )

                return "\n".join(
                    text_parts
                )

            return str(content)

        if last_ai:

            # ai_key = (
            #     _make_idempotency_key(
            #         "assistant",
            #         last_ai.content,
            #     )
            # )


            client.experience(

                scope=CORTEX_SCOPE,

                text=extract_text(last_ai.content),

                role="assistant",

                observed_at=now,

                idempotency_key=f"a-{uuid4()}",
            )


            print(
                "[CortexDB] Assistant response captured."
            )


    except Exception as e:

        print(
            "[CortexDB] Capture failed:",
            repr(e),
        )


    return {}


# ============================================================
# 25. CHAT NODE
# ============================================================

def chat_node(
    state: ChatState,
):

    messages = [SystemMessage(content=SYSTEM_PROMPT.format(TODAY=TODAY))]


    # --------------------------------------------------------
    # Add current-turn messages
    # --------------------------------------------------------

    messages.extend(state["messages"])


    # --------------------------------------------------------
    # Gemini
    # --------------------------------------------------------

    response = (llm_with_tools.invoke(messages))


    return {"messages": [response]}


# ============================================================
# 26. TOOL NODE
# ============================================================

tool_node = ToolNode(tools)


# ============================================================
# 27. BUILD LANGGRAPH
# ============================================================

graph = StateGraph(ChatState)

graph.add_node("recall_memory",recall_memory)

graph.add_node("chat_node",chat_node)

graph.add_node("tools",tool_node)

graph.add_node("capture_memory",capture_memory)

graph.add_edge(START,"recall_memory")

graph.add_edge("recall_memory","chat_node")

graph.add_conditional_edges("chat_node",tools_condition,{"tools": "tools", "__end__": "capture_memory"})

graph.add_edge("tools","chat_node")

graph.add_edge("capture_memory",END)


# ============================================================
# 28. COMPILE
# ============================================================

chatbot = graph.compile()
def build_chatbot(checkpointer):
    """Compile and return the LangGraph chatbot."""
    return graph.compile(
        checkpointer=checkpointer
    )

# ============================================================
# 29. TERMINAL CHAT
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 70)
    print(
        "📈 Agentic Financial RAG Chatbot"
    )
    print("=" * 70)

    print(
        f"LLM       : {MODEL_NAME}"
    )

    print(
        "Embedding : "
        f"{EMBEDDING_MODEL}"
    )

    print(
        "Retrieval : Dense + BM25 + RRF"
    )

    print(
        "Expansion : Previous + Current + Next"
    )

    print(
        "Reranker  : jina-reranker-v3.5"
    )

    print(
        "Final K   : 5"
    )

    print(
        "Memory    : CortexDB"
    )

    print(
        "Short-term memory: DISABLED"
    )

    print("=" * 70)


    with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
        
        checkpointer.setup()
        
        chatbot = build_chatbot(checkpointer)

        
        config = {
            "configurable": {
                "thread_id": "varsity_session_2026_08_24",
                "user_id": "student_002",  
            }
        }

        print(" Connected to Postgres (Checkpointer +). Ready!")

        while True:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["quit", "exit", "bye"]:
                break

            try:
                result = chatbot.invoke(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=config,
                )
            #     print(f"\nAssistant: {result['messages'][-1].content}")

            # except Exception as e:
            #     print(f"\nError: {e}")



            # ------------------------------------------------
            # Find final AI response
            # ------------------------------------------------
                def extract_text(content) -> str:
                    if isinstance(content, str):
                        return content

                    if isinstance(content, list):
                        text_parts = []

                        for block in content:
                            if isinstance(block, dict):
                                if block.get("type") == "text":
                                    text_parts.append(
                                        block.get("text", "")
                                    )

                        return "\n".join(
                            text_parts
                        )

                    return str(content)
                final_response = None


                for message in reversed(
                    result["messages"]
                ):

                    if (

                        isinstance(
                            message,
                            AIMessage,
                        )

                        and not message.tool_calls

                    ):

                        final_response = extract_text(message.content)

                        break


                if final_response:

                    print(
                        "\nAssistant:"
                    )

                    print(
                        final_response
                    )

                else:

                    print(
                        "\nAssistant: "
                        "No final response generated."
                    )


            except Exception as e:

                print(
                    "\nERROR:"
                )

                print(
                    repr(e)
                )
