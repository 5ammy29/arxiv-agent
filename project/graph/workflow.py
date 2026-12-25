from functools import partial

from langgraph.graph import END, START, StateGraph
from project.graph.nodes import (
    build_answer,
    generate_answer,
    handle_error,
    prepare_papers,
    process_query,
    retrieve_chunks,
    route_after_answer,
    route_after_chunking,
    route_after_query,
    route_after_retrieval,
    route_after_search,
    search_arxiv,
    search_paper,
    select_paper,
)
from project.application.retrieval.vector_index_cache import VectorIndexCache
from project.application.papers.prepare_paper import PaperPreparationService
from project.application.papers.processing_lock import PaperProcessingLockManager
from project.graph.state import AgentState
from project.nodes.answer import AnswerBuilder
from project.nodes.arxiv import ArxivClient
from project.nodes.llm import OllamaLLM
from project.nodes.query import QueryProcessor
from project.nodes.reranker import Reranker
from project.nodes.retriever import Retriever
from project.nodes.vector_store import VectorStore
from project.processing.chunker import TextChunker
from project.processing.pdf import PDFProcessor


def build_workflow(
    arxiv_client=None,
    pdf_processor=None,
    chunker=None,
    llm=None,
    query_processor=None,
    vector_store=None,
    vector_index_cache=None,
    reranker=None,
    retriever=None,
    answer_builder=None,
    checkpointer=None,
    candidates_per_paper: int = 5,
    final_top_k: int = 5,
    papers_per_query: int = 3,
):
    if papers_per_query < 1:
        raise ValueError("papers_per_query must be at least 1")

    if arxiv_client is None:
        arxiv_client = ArxivClient()

    if pdf_processor is None:
        pdf_processor = PDFProcessor()

    if chunker is None:
        chunker = TextChunker()

    if vector_store is None:
        vector_store = VectorStore()

    lock_manager = PaperProcessingLockManager()

    if vector_index_cache is None:
        vector_index_cache = VectorIndexCache(lock_manager=lock_manager)

    preparation_service = PaperPreparationService(
        pdf_processor=pdf_processor,
        chunker=chunker,
        lock_manager=lock_manager,
    )

    if llm is None:
        llm = OllamaLLM()

    if query_processor is None:
        query_processor = QueryProcessor(llm=llm)

    if reranker is None:
        reranker = Reranker()

    if retriever is None:
        retriever = Retriever(vector_store, reranker=reranker)

    if answer_builder is None:
        answer_builder = AnswerBuilder()

    graph = StateGraph(AgentState)

    graph.add_node(
        "process_query",
        partial(process_query, query_processor=query_processor),
    )
    graph.add_node(
        "search_arxiv",
        partial(search_arxiv, arxiv_client=arxiv_client),     # pre-fill arxiv_client so LangGraph only needs to pass state at runtime
    )
    graph.add_node(
        "search_paper",
        partial(search_paper, arxiv_client=arxiv_client),
    )
    graph.add_node(
        "select_paper",
        partial(select_paper, top_n=papers_per_query),
    )
    graph.add_node(
        "prepare_papers",
        partial(prepare_papers, preparation_service=preparation_service),
    )
    graph.add_node(
        "retrieve_chunks",
        partial(
            retrieve_chunks,
            vector_store=vector_store,
            retriever=retriever,
            vector_index_cache=vector_index_cache,
            candidates_per_paper=candidates_per_paper,
            final_top_k=final_top_k,
        ),
    )
    graph.add_node(
        "generate_answer",
        partial(generate_answer, llm=llm),
    )
    graph.add_node(
        "build_answer",
        partial(build_answer, answer_builder=answer_builder),
    )
    graph.add_node("error", handle_error)

    graph.add_edge(START, "process_query")
    graph.add_conditional_edges(
        "process_query",     # name of the node after which routing happens
        route_after_query,     # function that decides the next route
        {
            "search_arxiv": "search_arxiv",
            "search_paper": "search_paper",
            "retrieve_chunks": "retrieve_chunks",
            "error": "error",
        },     # mapping: returned string -> next node name
    )
    graph.add_conditional_edges(
        "search_arxiv",
        route_after_search,
        {
            "select_paper": "select_paper",
            "error": "error",
        },
    )
    graph.add_conditional_edges(
        "search_paper",
        route_after_search,
        {
            "select_paper": "select_paper",
            "error": "error",
        },
    )
    graph.add_edge("select_paper", "prepare_papers")
    graph.add_conditional_edges(
        "prepare_papers",
        route_after_chunking,
        {
            "retrieve_chunks": "retrieve_chunks",
            "error": "error",
        },
    )
    graph.add_conditional_edges(
        "retrieve_chunks",
        route_after_retrieval,
        {
            "generate_answer": "generate_answer",
            "error": "error",
        },
    )
    graph.add_conditional_edges(
        "generate_answer",
        route_after_answer,
        {
            "build_answer": "build_answer",
            "error": "error",
        },
    )
    graph.add_edge("build_answer", END)
    graph.add_edge("error", END)

    return graph.compile(checkpointer=checkpointer)
