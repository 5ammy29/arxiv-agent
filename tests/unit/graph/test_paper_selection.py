from types import SimpleNamespace

import pytest
import re

from project.graph.nodes import select_paper


def make_paper(arxiv_id, title, abstract=""):
    return SimpleNamespace(
        arxiv_id=arxiv_id,
        title=title,
        abstract=abstract,
    )


def test_selects_top_n_papers_by_relevance():
    papers = [
        make_paper(
            "1111.1111v1",
            "Unrelated Topic",
            "A study about something else.",
        ),
        make_paper(
            "2222.2222v1",
            "Retrieval Augmented Generation",
            "Combining retrieval with language models.",
        ),
        make_paper(
            "3333.3333v1",
            "Retrieval Methods for Language Models",
            "Generation using external knowledge.",
        ),
    ]

    result = select_paper(
        {
            "papers": papers,
            "processed_query": "retrieval augmented generation",
        },
        top_n=2,
    )

    assert len(result["selected_papers"]) == 2
    assert result["selected_papers"][0] == papers[1]
    assert result["selected_papers"][1] == papers[2]
    assert result["selected_paper"] == papers[1]


def test_selection_deduplicates_arxiv_versions():
    papers = [
        make_paper(
            "1234.5678v1",
            "Retrieval Augmented Generation",
        ),
        make_paper(
            "1234.5678v2",
            "Retrieval Augmented Generation",
        ),
        make_paper(
            "9876.5432v1",
            "Retrieval for Language Models",
        ),
    ]

    result = select_paper(
        {
            "papers": papers,
            "processed_query": "retrieval generation",
        },
        top_n=3,
    )

    assert len(result["selected_papers"]) == 2
    assert len({
        re.sub(r"v\d+$", "", p.arxiv_id)
        for p in result["selected_papers"]
    }) == 2


def test_selection_preserves_original_order_for_ties():
    papers = [
        make_paper("1111.1111v1", "Neural Networks"),
        make_paper("2222.2222v1", "Neural Networks"),
    ]

    result = select_paper(
        {
            "papers": papers,
            "processed_query": "neural networks",
        },
        top_n=2,
    )

    assert result["selected_papers"] == papers


def test_selection_rejects_empty_candidates():
    with pytest.raises(ValueError, match="No papers"):
        select_paper(
            {
                "papers": [],
                "processed_query": "transformers",
            }
        )


def test_selection_rejects_invalid_limit():
    with pytest.raises(ValueError, match="at least 1"):
        select_paper(
            {
                "papers": [
                    make_paper("1234.5678v1", "Transformers")
                ],
                "processed_query": "transformers",
            },
            top_n=0,
        )