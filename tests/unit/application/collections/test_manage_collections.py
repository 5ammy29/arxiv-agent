from unittest.mock import patch
from uuid import uuid4

import pytest

from project.application.collections import CollectionManagementService
from project.infrastructure.database import collections


@pytest.fixture
def service():
    return CollectionManagementService()


@pytest.fixture
def ids():
    return {
        "user_id": uuid4(),
        "collection_id": uuid4(),
        "paper_id": uuid4(),
    }


def test_create_collection(service, ids):
    expected = {"id": ids["collection_id"], "name": "Transformers"}

    with patch(
        "project.application.collections.manage_collections.collections.create_collection",
        return_value=expected,
    ) as create:
        result = service.create(ids["user_id"], "Transformers", "Research papers")

    assert result == expected
    create.assert_called_once_with(
        ids["user_id"], "Transformers", "Research papers"
    )


def test_get_collection(service, ids):
    expected = {"id": ids["collection_id"], "name": "Transformers"}

    with patch(
        "project.application.collections.manage_collections.collections.get_collection",
        return_value=expected,
    ) as get:
        result = service.get(ids["collection_id"], ids["user_id"])

    assert result == expected
    get.assert_called_once_with(ids["collection_id"], ids["user_id"])


def test_get_collection_returns_none_when_not_found(service, ids):
    with patch(
        "project.application.collections.manage_collections.collections.get_collection",
        return_value=None,
    ):
        result = service.get(ids["collection_id"], ids["user_id"])

    assert result is None


def test_list_collections(service, ids):
    expected = [{"id": ids["collection_id"], "name": "Transformers"}]

    with patch(
        "project.application.collections.manage_collections.collections.list_collections",
        return_value=expected,
    ) as list_collections:
        result = service.list_collections(ids["user_id"], limit=10, offset=5)

    assert result == expected
    list_collections.assert_called_once_with(ids["user_id"], 10, 5)


def test_update_collection(service, ids):
    expected = {
        "id": ids["collection_id"],
        "name": "Updated name",
        "description": None,
    }

    with patch(
        "project.application.collections.manage_collections.collections.update_collection",
        return_value=expected,
    ) as update:
        result = service.update(
            ids["collection_id"],
            ids["user_id"],
            name="Updated name",
            description=None,
        )

    assert result == expected
    update.assert_called_once_with(
        ids["collection_id"],
        ids["user_id"],
        name="Updated name",
        description=None,
    )


def test_update_collection_preserves_unset_fields(service, ids):
    with patch(
        "project.application.collections.manage_collections.collections.update_collection",
        return_value=None,
    ) as update:
        result = service.update(ids["collection_id"], ids["user_id"])

    assert result is None
    update.assert_called_once_with(
        ids["collection_id"],
        ids["user_id"],
        name=collections._UNSET,
        description=collections._UNSET,
    )


def test_delete_collection(service, ids):
    with patch(
        "project.application.collections.manage_collections.collections.delete_collection",
        return_value=True,
    ) as delete:
        result = service.delete(ids["collection_id"], ids["user_id"])

    assert result is True
    delete.assert_called_once_with(ids["collection_id"], ids["user_id"])


def test_add_paper_to_collection(service, ids):
    with patch(
        "project.application.collections.manage_collections.collections.add_paper_to_collection",
        return_value=True,
    ) as add_paper:
        result = service.add_paper(
            ids["collection_id"],
            ids["paper_id"],
            ids["user_id"],
        )

    assert result is True
    add_paper.assert_called_once_with(
        ids["collection_id"],
        ids["paper_id"],
        ids["user_id"],
    )


def test_add_duplicate_paper_returns_false(service, ids):
    with patch(
        "project.application.collections.manage_collections.collections.add_paper_to_collection",
        return_value=False,
    ):
        result = service.add_paper(
            ids["collection_id"],
            ids["paper_id"],
            ids["user_id"],
        )

    assert result is False


def test_remove_paper_from_collection(service, ids):
    with patch(
        "project.application.collections.manage_collections.collections.remove_paper_from_collection",
        return_value=True,
    ) as remove_paper:
        result = service.remove_paper(
            ids["collection_id"],
            ids["paper_id"],
            ids["user_id"],
        )

    assert result is True
    remove_paper.assert_called_once_with(
        ids["collection_id"],
        ids["paper_id"],
        ids["user_id"],
    )


def test_list_collection_papers(service, ids):
    expected = [{"id": ids["paper_id"], "title": "Attention Is All You Need"}]

    with patch(
        "project.application.collections.manage_collections.collections.get_collection_papers",
        return_value=expected,
    ) as get_papers:
        result = service.list_papers(ids["collection_id"], ids["user_id"])

    assert result == expected
    get_papers.assert_called_once_with(
        ids["collection_id"],
        ids["user_id"],
    )


def test_repository_errors_are_propagated(service, ids):
    with patch(
        "project.application.collections.manage_collections.collections.create_collection",
        side_effect=ValueError("Collection name cannot be empty."),
    ):
        with pytest.raises(ValueError, match="Collection name cannot be empty"):
            service.create(ids["user_id"], "")
