from datetime import datetime
from types import SimpleNamespace
from uuid import uuid4
from unittest.mock import patch

from project.graph.nodes import prepare_papers
from project.nodes.arxiv import Paper
from project.processing.chunker import TextChunk


def make_paper(arxiv_id, title):
    now = datetime.now()
    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        authors=["Test Author"],
        abstract="Test abstract",
        published=now,
        updated=now,
        url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        categories=["cs.AI"],
    )


def make_result():
    return SimpleNamespace(
        pdf_path="paper.pdf",
        chunks=[TextChunk(chunk_id=0, page=1, text="Test content")],
        content_fingerprint="content-fingerprint",
        chunking_fingerprint="chunking-fingerprint",
        error=None,
    )


class FakePreparationService:
    def __init__(self, failures=None):
        self.failures = failures or set()
        self.calls = []

    def prepare(self, pdf_url, arxiv_id, paper_id):
        self.calls.append(arxiv_id)

        if arxiv_id in self.failures:
            return SimpleNamespace(error="Preparation failed")

        return make_result()


def test_prepares_all_selected_papers():
    papers = [
        make_paper("1234.0001v1", "Paper One"),
        make_paper("1234.0002v1", "Paper Two"),
    ]
    service = FakePreparationService()

    with patch(
        "project.graph.nodes.register_paper",
        side_effect=lambda data: {"id": uuid4()},
    ):
        output = prepare_papers(
            {"selected_papers": papers},
            service,
        )

    assert len(output["prepared_papers"]) == 2
    assert all(
        paper["status"] == "success"
        for paper in output["prepared_papers"]
    )
    assert len(service.calls) == 2
    assert output["paper_id"] == output["prepared_papers"][0]["paper_id"]


def test_one_paper_failure_does_not_stop_others():
    papers = [
        make_paper("1234.0001v1", "Paper One"),
        make_paper("1234.0002v1", "Paper Two"),
    ]
    service = FakePreparationService(
        failures={"1234.0001v1"}
    )

    with patch(
        "project.graph.nodes.register_paper",
        side_effect=lambda data: {"id": uuid4()},
    ):
        output = prepare_papers(
            {"selected_papers": papers},
            service,
        )

    assert output["prepared_papers"][0]["status"] == "failed"
    assert output["prepared_papers"][1]["status"] == "success"
    assert len(service.calls) == 2


def test_registration_failure_does_not_stop_others():
    papers = [
        make_paper("1234.0001v1", "Paper One"),
        make_paper("1234.0002v1", "Paper Two"),
    ]
    service = FakePreparationService()

    with patch(
        "project.graph.nodes.register_paper",
        side_effect=[
            RuntimeError("Database unavailable"),
            {"id": uuid4()},
        ],
    ):
        output = prepare_papers(
            {"selected_papers": papers},
            service,
        )

    assert output["prepared_papers"][0]["status"] == "failed"
    assert output["prepared_papers"][1]["status"] == "success"
    assert service.calls == ["1234.0002v1"]


def test_all_papers_failing_returns_error():
    papers = [
        make_paper("1234.0001v1", "Paper One"),
        make_paper("1234.0002v1", "Paper Two"),
    ]
    service = FakePreparationService(
        failures={"1234.0001v1", "1234.0002v1"}
    )

    with patch(
        "project.graph.nodes.register_paper",
        side_effect=lambda data: {"id": uuid4()},
    ):
        output = prepare_papers(
            {"selected_papers": papers},
            service,
        )

    assert all(
        paper["status"] == "failed"
        for paper in output["prepared_papers"]
    )
    assert "error" in output


def test_only_first_successful_paper_is_active():
    papers = [
        make_paper("1234.0001v1", "Paper One"),
        make_paper("1234.0002v1", "Paper Two"),
    ]
    service = FakePreparationService()
    associations = []

    with (
        patch(
            "project.graph.nodes.register_paper",
            side_effect=lambda data: {"id": uuid4()},
        ),
        patch(
            "project.graph.nodes.add_paper_to_session",
            side_effect=lambda **kwargs: associations.append(kwargs),
        ),
    ):
        prepare_papers(
            {
                "selected_papers": papers,
                "session_id": str(uuid4()),
            },
            service,
        )

    assert [item["is_active"] for item in associations] == [
        True,
        False,
    ]


def test_preparation_works_without_session():
    paper = make_paper("1234.0001v1", "Paper One")
    service = FakePreparationService()

    with (
        patch(
            "project.graph.nodes.register_paper",
            return_value={"id": uuid4()},
        ),
        patch(
            "project.graph.nodes.add_paper_to_session",
        ) as associate,
    ):
        output = prepare_papers(
            {"selected_papers": [paper]},
            service,
        )

    associate.assert_not_called()
    assert output["prepared_papers"][0]["status"] == "success"


def test_next_paper_becomes_active_if_first_association_fails():
    papers = [
        make_paper("1234.0001v1", "Paper One"),
        make_paper("1234.0002v1", "Paper Two"),
    ]
    service = FakePreparationService()
    associations = []

    def associate(**kwargs):
        associations.append(kwargs)

        if len(associations) == 1:
            raise RuntimeError("Session association failed")

    with (
        patch(
            "project.graph.nodes.register_paper",
            side_effect=lambda data: {"id": uuid4()},
        ),
        patch(
            "project.graph.nodes.add_paper_to_session",
            side_effect=associate,
        ),
    ):
        output = prepare_papers(
            {
                "selected_papers": papers,
                "session_id": str(uuid4()),
            },
            service,
        )

    assert len(output["prepared_papers"]) == 2

    assert all(
        paper["status"] == "success"
        for paper in output["prepared_papers"]
    )

    assert [item["is_active"] for item in associations] == [
        True,
        True,
    ]

    assert output["prepared_papers"][0]["session_error"] is not None
    assert output["prepared_papers"][1]["session_error"] is None
