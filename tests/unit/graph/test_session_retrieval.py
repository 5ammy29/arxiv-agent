from uuid import uuid4
from unittest.mock import patch

from project.graph.nodes import retrieve_chunks, route_after_query
from project.nodes.vector_store import SearchResult
from project.processing.chunker import TextChunk


class Cache:
    def get_or_build_index(self, paper_id, chunks, vector_store, **kwargs):
        vector_store.current = str(paper_id)


class Store:
    def __init__(self, responses):
        self.responses = responses
        self.current = None

    def search(self, query, top_k):
        return list(self.responses[self.current])


class Reranker:
    def __init__(self):
        self.received = []

    def rerank(self, query, results):
        self.received = list(results)
        return sorted(results, key=lambda item: item.chunk.text, reverse=True)


class Retriever:
    def __init__(self, reranker):
        self.reranker = reranker


def paper(paper_id, arxiv_id, title):
    return {"id": paper_id, "arxiv_id": arxiv_id, "title": title}


def content(chunk_id, page, text):
    return {"pages": [], "chunks": [{"chunk_id": chunk_id, "page_number": page, "text": text}]}


def test_session_retrieval_globally_reranks_and_preserves_metadata():
    ids = [str(uuid4()) for _ in range(3)]
    papers = [paper(ids[0], "onev1", "One"), paper(ids[1], "twov2", "Two"), paper(ids[2], "threev1", "Three")]
    store = Store({
        ids[0]: [SearchResult(TextChunk(0, 1, "alpha"), .9)],
        ids[1]: [SearchResult(TextChunk(0, 2, "bravo"), .8)],
        ids[2]: [SearchResult(TextChunk(0, 3, "charlie"), .7)],
    })
    reranker = Reranker()
    state = {
        "session_id": str(uuid4()), "paper_id": ids[0], "processed_query": "compare",
        "chunks": [{"chunk_id": 0, "page": 1, "text": "alpha"}],
        "content_fingerprint": "content", "chunking_fingerprint": "chunking",
        "selected_paper": type("Paper", (), {"arxiv_id": "onev1", "title": "One"})(),
    }
    with patch("project.graph.nodes.get_session_papers", return_value=papers), patch(
        "project.graph.nodes.get_paper_content", side_effect=[content(0, 2, "bravo"), content(0, 3, "charlie")]
    ), patch("project.graph.nodes.get_paper_artifact", return_value={"content_fingerprint": "content", "chunking_fingerprint": "chunking"}):
        output = retrieve_chunks(state, store, Retriever(reranker), Cache(), candidates_per_paper=2, final_top_k=3)

    assert {result.paper_id for result in reranker.received} == set(ids)
    assert [item["arxiv_id"] for item in output["results"]] == ["threev1", "twov2", "onev1"]
    assert output["results"][0]["chunk"]["page"] == 3
    assert output["results"][0]["paper_title"] == "Three"


def test_session_retrieval_deduplicates_and_survives_one_paper_failure():
    first, broken, last = [str(uuid4()) for _ in range(3)]
    papers = [paper(first, "firstv1", "First"), paper(broken, "brokenv1", "Broken"), paper(last, "lastv1", "Last")]
    duplicate = SearchResult(TextChunk(0, 1, "same"), .9)
    store = Store({first: [duplicate, duplicate], last: [SearchResult(TextChunk(1, 4, "last"), .8)]})
    state = {"session_id": str(uuid4()), "paper_id": first, "processed_query": "q", "chunks": [{"chunk_id": 0, "page": 1, "text": "same"}], "selected_paper": type("Paper", (), {"arxiv_id": "firstv1", "title": "First"})()}
    with patch("project.graph.nodes.get_session_papers", return_value=papers), patch(
        "project.graph.nodes.get_paper_content", side_effect=[RuntimeError("unavailable"), content(1, 4, "last")]
    ), patch("project.graph.nodes.get_paper_artifact", return_value={}):
        output = retrieve_chunks(state, store, Retriever(None), Cache())

    assert len(output["results"]) == 2
    assert {item["arxiv_id"] for item in output["results"]} == {"firstv1", "lastv1"}


def test_resumed_session_routes_directly_to_session_retrieval():
    assert route_after_query({
        "processed_query": "compare their methods",
        "session_id": str(uuid4()),
        "paper_id": str(uuid4()),
        "chunks": [{"chunk_id": 0, "page": 1, "text": "stored"}],
        "paper": None,
    }) == "retrieve_chunks"


class RecordingCache(Cache):
    def __init__(self):
        self.calls = []

    def get_or_build_index(
        self,
        paper_id,
        chunks,
        vector_store,
        content_fingerprint=None,
        chunking_fingerprint=None,
    ):
        self.calls.append({
            "paper_id": str(paper_id),
            "chunks": chunks,
            "content_fingerprint": content_fingerprint,
            "chunking_fingerprint": chunking_fingerprint,
        })
        super().get_or_build_index(paper_id, chunks, vector_store)


def prepared_paper(paper_id, arxiv_id, title, text, page=1, status="success"):
    return {
        "paper_id": paper_id,
        "arxiv_id": arxiv_id,
        "title": title,
        "chunks": [
            {"chunk_id": 0, "page": page, "text": text}
        ],
        "content_fingerprint": f"content-{arxiv_id}",
        "chunking_fingerprint": f"chunking-{arxiv_id}",
        "status": status,
    }


def test_current_query_retrieval_uses_only_prepared_papers():
    selected_id = str(uuid4())
    historical_id = str(uuid4())

    state = {
        "session_id": str(uuid4()),
        "processed_query": "compare methods",
        "prepared_papers": [
            prepared_paper(
                selected_id, "selectedv1", "Selected", "selected content"
            )
        ],
    }

    store = Store({
        selected_id: [
            SearchResult(TextChunk(0, 1, "selected content"), .9)
        ]
    })
    cache = RecordingCache()

    with patch(
        "project.graph.nodes.get_session_papers"
    ) as get_session_papers:
        output = retrieve_chunks(
            state, store, Retriever(None), cache
        )

    get_session_papers.assert_not_called()

    assert len(output["results"]) == 1
    assert output["results"][0]["arxiv_id"] == "selectedv1"
    assert [call["paper_id"] for call in cache.calls] == [selected_id]
    assert historical_id not in [
        call["paper_id"] for call in cache.calls
    ]


def test_multi_paper_retrieval_uses_each_prepared_papers_own_chunks():
    first_id, second_id = [str(uuid4()) for _ in range(2)]

    state = {
        "processed_query": "compare methods",
        "prepared_papers": [
            prepared_paper(
                first_id, "firstv1", "First", "first content", page=2
            ),
            prepared_paper(
                second_id, "secondv1", "Second", "second content", page=5
            ),
        ],
    }

    store = Store({
        first_id: [
            SearchResult(TextChunk(0, 2, "first content"), .9)
        ],
        second_id: [
            SearchResult(TextChunk(0, 5, "second content"), .8)
        ],
    })
    cache = RecordingCache()

    output = retrieve_chunks(
        state, store, Retriever(None), cache
    )

    calls = {
        call["paper_id"]: call
        for call in cache.calls
    }

    assert set(calls) == {first_id, second_id}

    assert calls[first_id]["chunks"][0].text == "first content"
    assert calls[first_id]["chunks"][0].page == 2
    assert calls[first_id]["content_fingerprint"] == "content-firstv1"
    assert calls[first_id]["chunking_fingerprint"] == "chunking-firstv1"

    assert calls[second_id]["chunks"][0].text == "second content"
    assert calls[second_id]["chunks"][0].page == 5
    assert calls[second_id]["content_fingerprint"] == "content-secondv1"
    assert calls[second_id]["chunking_fingerprint"] == "chunking-secondv1"

    assert {item["arxiv_id"] for item in output["results"]} == {
        "firstv1", "secondv1"
    }


def test_retrieval_skips_failed_prepared_papers():
    successful_id, failed_id = [str(uuid4()) for _ in range(2)]

    state = {
        "processed_query": "compare methods",
        "prepared_papers": [
            prepared_paper(
                successful_id,
                "successv1",
                "Successful",
                "available content",
            ),
            prepared_paper(
                failed_id,
                "failedv1",
                "Failed",
                "",
                status="failed",
            ),
        ],
    }

    store = Store({
        successful_id: [
            SearchResult(TextChunk(0, 1, "available content"), .9)
        ]
    })
    cache = RecordingCache()

    output = retrieve_chunks(
        state, store, Retriever(None), cache
    )

    assert len(output["results"]) == 1
    assert output["results"][0]["arxiv_id"] == "successv1"
    assert [call["paper_id"] for call in cache.calls] == [successful_id]
    assert failed_id not in [
        call["paper_id"] for call in cache.calls
    ]
