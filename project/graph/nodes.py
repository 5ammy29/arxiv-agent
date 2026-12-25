import logging
import re
from uuid import UUID

from langchain_core.messages import AIMessage

from project.application.retrieval.vector_index_cache import VectorIndexCache
from project.application.retrieval.evidence import (
    chunk_from_record,
    chunk_to_record,
    result_from_record,
    result_to_record,
)
from project.application.papers.prepare_paper import PaperPreparationService
from project.graph.state import AgentState
from project.infrastructure.database.papers import (
    add_paper_to_session,
    get_paper_artifact,
    get_paper_content,
    get_session_papers,
    register_paper,
)
from project.nodes.answer import AnswerBuilder
from project.nodes.arxiv import ArxivClient, ArxivError
from project.nodes.llm import LLMError, OllamaLLM
from project.nodes.query import QueryProcessor
from project.nodes.retriever import Retriever
from project.nodes.vector_store import VectorStore
from project.processing.chunker import TextChunk


logger = logging.getLogger(__name__)


def process_query(state: AgentState, query_processor: QueryProcessor):
    try:
        processed_query = query_processor.process(state["query"])
    except LLMError:
        logger.exception("Query processing failed.")
        return {"error": "Failed to process query"}
    except (TypeError, ValueError) as error:
        return {"error": str(error)}
    except Exception:
        logger.exception("Unexpected query processing failure.")
        return {"error": "Unexpected error while processing query"}

    return {"processed_query": processed_query}


def route_after_query(state: AgentState):     # returns a string, and LangGraph uses that string to determine which node to execute next
    if not state.get("processed_query"):
        return "error"

    if state.get("paper"):     # if the user has provided a paper identifier
        return "search_paper"

    if state.get("session_id") and state.get("paper_id") and state.get("chunks"):     # checks whether your LangGraph workflow already has a paper loaded and processed in an existing research session
        return "retrieve_chunks"

    return "search_arxiv"     # default route when the user asks about a general research topic


def search_arxiv(state: AgentState, arxiv_client: ArxivClient):
    try:
        papers = arxiv_client.search_by_topic(state["processed_query"])
    except ArxivError:
        logger.exception("arXiv search failed.")     # log the error message and full exception traceback to help debug the failure
        return {"papers": [], "error": "Failed to search arXiv"}
    except Exception:
        logger.exception("Unexpected arXiv search failure.")
        return {"papers": [], "error": "Unexpected error while searching arXiv"}

    if not papers:
        return {"papers": [], "error": "No papers found for the query"}

    return {"papers": papers}


def select_paper(state: AgentState, top_n: int = 3):
    papers = state.get("papers", [])

    if not papers:
        raise ValueError("No papers available for selection")

    if top_n < 1:
        raise ValueError("top_n must be at least 1")

    query = state["processed_query"].lower()
    query_terms = set(re.findall(r"\b[a-z0-9]+\b", query))

    scored_papers = []

    for index, paper in enumerate(papers):
        title_terms = set(
            re.findall(r"\b[a-z0-9]+\b", paper.title.lower())
        )
        abstract_terms = set(
            re.findall(r"\b[a-z0-9]+\b", paper.abstract.lower())
        )

        score = (
            2 * len(query_terms & title_terms)
            + len(query_terms & abstract_terms)
        )

        scored_papers.append((score, index, paper))

    scored_papers.sort(key=lambda item: item[0], reverse=True)

    selected_papers = []
    seen_ids = set()

    for _, _, paper in scored_papers:
        canonical_id = re.sub(
            r"v\d+$",
            "",
            paper.arxiv_id.strip().lower(),
        )

        if canonical_id in seen_ids:
            continue

        seen_ids.add(canonical_id)
        selected_papers.append(paper)

        if len(selected_papers) == top_n:
            break

    return {
        "selected_papers": selected_papers,
        "selected_paper": selected_papers[0],
    }


def prepare_paper(state: AgentState, preparation_service: PaperPreparationService):
    paper = state["selected_paper"]

    try:
        paper_record = register_paper({
            "arxiv_id": paper.arxiv_id,
            "title": paper.title,
            "authors": paper.authors,
            "abstract": paper.abstract,
            "published": paper.published,
            "updated": paper.updated,
            "url": paper.url,
            "pdf_url": paper.pdf_url,
            "categories": paper.categories,
        })
    except (ValueError, KeyError) as error:
        logger.exception("Paper registration failed.")
        return {"error": f"Failed to register paper: {error}"}
    except Exception:
        logger.exception("Unexpected database error during paper registration.")
        return {"error": "Failed to register paper"}

    paper_id = paper_record["id"]

    try:
        result = preparation_service.prepare(
            pdf_url=paper.pdf_url,
            arxiv_id=paper.arxiv_id,
            paper_id=paper_id,
        )
    except Exception:
        logger.exception("Unexpected coordinated paper preparation failure.")
        return {"error": "Failed to prepare paper"}

    if result.error:
        return {"error": result.error}

    session_id = state.get("session_id")

    if session_id:
        try:
            add_paper_to_session(
                session_id=UUID(str(session_id)),
                paper_id=UUID(str(paper_id)),
                is_active=True,
            )
        except Exception:
            logger.exception("Failed to associate paper with session.")
            return {"error": "Failed to associate paper with session"}

    return {
        "pdf_path": result.pdf_path,
        "paper_id": str(paper_id),
        "chunks": [chunk_to_record(chunk) for chunk in result.chunks or []],
        "content_fingerprint": result.content_fingerprint,
        "chunking_fingerprint": result.chunking_fingerprint,
    }


def prepare_papers(
    state: AgentState,
    preparation_service: PaperPreparationService,
):
    papers = state.get("selected_papers") or []

    if not papers and state.get("selected_paper"):
        papers = [state["selected_paper"]]

    if not papers:
        return {
            "prepared_papers": [],
            "error": "No papers available for preparation",
        }

    prepared_papers = []
    session_id = state.get("session_id")
    active_assigned = False

    for paper in papers:
        record = {
            "paper_id": None,
            "arxiv_id": paper.arxiv_id,
            "title": paper.title,
            "pdf_path": None,
            "chunks": [],
            "content_fingerprint": None,
            "chunking_fingerprint": None,
            "status": "failed",
            "error": None,
            "session_error": None,
        }

        try:
            paper_record = register_paper({
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "authors": paper.authors,
                "abstract": paper.abstract,
                "published": paper.published,
                "updated": paper.updated,
                "url": paper.url,
                "pdf_url": paper.pdf_url,
                "categories": paper.categories,
            })
            paper_id = paper_record["id"]
            record["paper_id"] = str(paper_id)

        except Exception:
            logger.exception(
                "Failed to register paper %s", paper.arxiv_id
            )
            record["error"] = "Registration failed"
            prepared_papers.append(record)
            continue

        try:
            result = preparation_service.prepare(
                pdf_url=paper.pdf_url,
                arxiv_id=paper.arxiv_id,
                paper_id=paper_id,
            )
        except Exception as error:
            logger.exception(
                "Unexpected preparation failure for %s",
                paper.arxiv_id,
            )
            record["error"] = "Unexpected paper preparation failure"
            prepared_papers.append(record)
            continue

        if result.error:
            record["error"] = result.error
            prepared_papers.append(record)
            continue

        record.update({
            "pdf_path": result.pdf_path,
            "chunks": [
                chunk_to_record(chunk)
                for chunk in result.chunks or []
            ],
            "content_fingerprint": result.content_fingerprint,
            "chunking_fingerprint": result.chunking_fingerprint,
            "status": "success",
        })

        if session_id:
            try:
                add_paper_to_session(
                    session_id=UUID(str(session_id)),
                    paper_id=UUID(str(paper_id)),
                    is_active=not active_assigned,
                )
                active_assigned = True
            except Exception as error:
                logger.exception(
                    "Failed to associate paper %s with session",
                    paper.arxiv_id,
                )
                record["session_error"] = str(error)

        prepared_papers.append(record)

    successful = [
        paper for paper in prepared_papers
        if paper["status"] == "success"
    ]

    output = {"prepared_papers": prepared_papers}

    if not successful:
        output["error"] = "Failed to prepare all selected papers"
        return output

    first = successful[0]
    output.update({
        "paper_id": first["paper_id"],
        "pdf_path": first["pdf_path"],
        "chunks": first["chunks"],
        "content_fingerprint": first["content_fingerprint"],
        "chunking_fingerprint": first["chunking_fingerprint"],
    })

    return output


def parse_and_chunk(
    state: AgentState,
    preparation_service: PaperPreparationService,
):
    paper = state["selected_paper"]

    try:
        result = preparation_service.parse_and_chunk(
            pdf_path=state["pdf_path"],
            arxiv_id=paper.arxiv_id,
            paper_id=state["paper_id"],
        )
    except Exception:
        logger.exception("Unexpected parse and chunk service failure.")
        return {"chunks": [], "error": "Failed to process paper content"}

    if result.error:
        return {
            "chunks": [chunk_to_record(chunk) for chunk in result.chunks or []],
            "error": result.error,
        }

    return {
        "chunks": [chunk_to_record(chunk) for chunk in result.chunks or []],
        "content_fingerprint": result.content_fingerprint,
        "chunking_fingerprint": result.chunking_fingerprint,
    }


def retrieve_chunks(
    state: AgentState,
    vector_store: VectorStore,
    retriever: Retriever,
    vector_index_cache: VectorIndexCache,
    candidates_per_paper: int = 5,
    final_top_k: int = 5,
):
    session_id = state.get("session_id")
    current_paper_id = (
        str(state["paper_id"]) if state.get("paper_id") else None
    )

    prepared_records = state.get("prepared_papers") or []
    prepared_by_id = {}

    if prepared_records:
        successful = [
            paper for paper in prepared_records
            if paper.get("status") == "success"
        ]

        prepared_by_id = {
            str(paper["paper_id"]): paper
            for paper in successful
            if paper.get("paper_id")
        }

        if not prepared_by_id:
            return {
                "results": [],
                "error": "No successfully prepared papers available for retrieval",
            }

        # Current-query papers are authoritative.
        retrieval_papers = [
            {
                "id": paper_id,
                "arxiv_id": paper["arxiv_id"],
                "title": paper["title"],
            }
            for paper_id, paper in prepared_by_id.items()
        ]

    else:
        # Fallback for resumed sessions and legacy single-paper states.
        try:
            retrieval_papers = (
                get_session_papers(UUID(str(session_id)))
                if session_id else []
            )
        except Exception:
            logger.exception(
                "Failed to resolve session papers | session_id=%s",
                session_id,
            )
            return {
                "results": [],
                "error": "Failed to resolve the session's papers",
            }

        if not retrieval_papers:
            selected = state.get("selected_paper")

            if not current_paper_id or not selected:
                return {
                    "results": [],
                    "error": "No papers available for retrieval",
                }

            retrieval_papers = [{
                "id": current_paper_id,
                "arxiv_id": selected.arxiv_id,
                "title": selected.title,
            }]

    logger.info(
        "Retrieval papers resolved | session_id=%s | papers=%s",
        session_id,
        [str(paper["id"]) for paper in retrieval_papers],
    )

    candidates = []

    for paper in retrieval_papers:
        paper_id = str(paper["id"])

        try:
            if paper_id in prepared_by_id:
                # Use chunks prepared specifically for this query.
                prepared = prepared_by_id[paper_id]

                chunks = [
                    chunk_from_record(chunk)
                    for chunk in prepared.get("chunks", [])
                ]
                content_fingerprint = prepared.get(
                    "content_fingerprint"
                )
                chunking_fingerprint = prepared.get(
                    "chunking_fingerprint"
                )

            elif paper_id == current_paper_id:
                # Legacy single-paper in-memory fallback.
                chunks = [
                    chunk_from_record(chunk)
                    for chunk in state.get("chunks", [])
                ]
                content_fingerprint = state.get(
                    "content_fingerprint"
                )
                chunking_fingerprint = state.get(
                    "chunking_fingerprint"
                )

            else:
                # Load papers from storage for resumed sessions.
                content = get_paper_content(UUID(paper_id))
                artifact = get_paper_artifact(UUID(paper_id)) or {}

                chunks = [
                    TextChunk(
                        chunk_id=row["chunk_id"],
                        page=row["page_number"],
                        text=row["text"],
                    )
                    for row in content["chunks"]
                ]

                content_fingerprint = artifact.get(
                    "content_fingerprint"
                )
                chunking_fingerprint = artifact.get(
                    "chunking_fingerprint"
                )

            if not chunks:
                logger.warning(
                    "Paper retrieval skipped | paper_id=%s | reason=no_chunks",
                    paper_id,
                )
                continue

            vector_index_cache.get_or_build_index(
                paper_id=paper_id,
                chunks=chunks,
                vector_store=vector_store,
                content_fingerprint=content_fingerprint,
                chunking_fingerprint=chunking_fingerprint,
            )

            paper_results = vector_store.search(
                state["processed_query"],
                top_k=candidates_per_paper,
            )

            for result in paper_results:
                result.paper_id = paper_id
                result.arxiv_id = paper["arxiv_id"]
                result.paper_title = paper["title"]

            candidates.extend(paper_results)

            logger.info(
                "Paper retrieval completed | paper_id=%s | arxiv_id=%s | candidates=%d",
                paper_id,
                paper["arxiv_id"],
                len(paper_results),
            )

        except Exception:
            logger.exception(
                "Paper retrieval failed | paper_id=%s | session_id=%s",
                paper_id,
                session_id,
            )

    # Deduplicate candidates by paper and chunk.
    deduplicated = []
    seen = set()

    for result in candidates:
        key = (result.paper_id, result.chunk.chunk_id)

        if key not in seen:
            seen.add(key)
            deduplicated.append(result)

    logger.info(
        "Retrieval candidates merged | total=%d | deduplicated=%d",
        len(candidates),
        len(deduplicated),
    )

    if not deduplicated:
        return {
            "results": [],
            "error": "No relevant information was found in the available papers",
        }

    # Preserve global reranking.
    ranked = (
        retriever.reranker.rerank(
            state["processed_query"],
            deduplicated,
        )
        if retriever.reranker
        else sorted(
            deduplicated,
            key=lambda result: result.score,
            reverse=True,
        )
    )

    final_results = ranked[:final_top_k]

    logger.info(
        "Global reranking completed | candidates=%d | final_hits=%d",
        len(deduplicated),
        len(final_results),
    )

    for rank, result in enumerate(final_results, 1):
        logger.info(
            "Final evidence | rank=%d | paper_id=%s | chunk_id=%s",
            rank,
            result.paper_id,
            result.chunk.chunk_id,
        )

    return {
        "results": [
            result_to_record(result)
            for result in final_results
        ]
    }


def generate_answer(state: AgentState, llm: OllamaLLM):
    try:
        messages = state.get("messages", [])

        answer = llm.generate_answer(
            state["query"],
            [result_from_record(result) for result in state["results"]],
            messages[:-1],
        )
    except LLMError:
        logger.exception("Answer generation failed.")
        return {"error": "Failed to generate answer"}
    except Exception:
        logger.exception("Unexpected answer generation failure.")
        return {"error": "Unexpected error while generating answer"}

    return {"answer": answer}


def route_after_search(state: AgentState):
    if state.get("papers"):
        return "select_paper"

    return "error"


def handle_error(state: AgentState):
    return {"answer": state.get("error", "No relevant papers were found.")}


def build_answer(state: AgentState, answer_builder: AnswerBuilder):
    answer = answer_builder.build(
        state["answer"],
        state.get("selected_paper"),
        [result_from_record(result) for result in state["results"]],
    )

    return {
        "answer": answer,
        "messages": [AIMessage(content=answer)],
    }


def route_after_chunking(state: AgentState):
    if state.get("chunks"):
        return "retrieve_chunks"

    return "error"


def route_after_retrieval(state: AgentState):
    if state.get("results"):
        return "generate_answer"

    return "error"


def route_after_download(state: AgentState):
    if state.get("pdf_path"):
        return "parse_and_chunk"

    return "error"


def route_after_answer(state: AgentState):
    if state.get("answer"):
        return "build_answer"

    return "error"


def search_paper(state: AgentState, arxiv_client: ArxivClient):
    try:
        paper = arxiv_client.search_by_id(state["paper"])
    except Exception:
        logger.exception("Failed to find paper on arXiv.")
        return {"papers": [], "error": "Failed to find paper"}

    if paper is None:
        return {"papers": [], "error": "Paper not found"}

    return {"papers": [paper]}
