import time
from graph.state import AgentState
from services.query_service import QueryServiceClient
from config import settings
import logging

log = logging.getLogger(__name__)

_client = QueryServiceClient(base_url=settings.QUERY_SERVICE_URL)


async def call_query_service(state: AgentState) -> dict:
    """
    Calls the existing RAG Query Service at :8002 with the reformulated query.
    This node treats the Query Service as a black box tool.

    No changes to the Query Service are required.
    The node stores the answer and retrieved documents in state
    for the evaluator to inspect.
    """
    t0 = time.time()

    try:
        result = await _client.search(
            query=state["reformulated_query"],
            filters={},
        )
        latency_ms = round((time.time() - t0) * 1000)

        # Handle QueryResultsResponse shape: {results: [{answers: [...], documents: [...]]}
        # Extract from nested structure
        if "results" in result and len(result["results"]) > 0:
            first_result = result["results"][0]
            # Get answer from answers array
            answers = first_result.get("answers", [])
            answer_text = answers[0].get("answer", "") if answers else ""
            # Get documents
            documents = first_result.get("documents", [])
        else:
            # Fallback to flat structure
            answer_text = result.get("answer", "")
            documents = result.get("documents", [])

        log.info("Query service responded", extra={
            "chat_id": state["chat_id"],
            "query": state["reformulated_query"],
            "answer_length": len(answer_text),
            "doc_count": len(documents),
            "latency_ms": latency_ms,
        })

        metadata = state.get("turn_metadata", {})
        metadata["rag_latency_ms"] = latency_ms
        metadata["doc_count"] = len(documents)

        return {
            "raw_rag_answer": answer_text,
            "retrieved_docs": documents,
            "turn_metadata": metadata,
        }

    except Exception as e:
        log.error("Query service call failed", extra={
            "chat_id": state["chat_id"],
            "error": str(e),
        })
        return {
            "raw_rag_answer": "",
            "retrieved_docs": [],
            "answer_quality": "no_context",
            "quality_reason": f"Query service unreachable: {str(e)}",
        }
