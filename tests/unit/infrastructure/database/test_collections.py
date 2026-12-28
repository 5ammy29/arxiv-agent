from uuid import uuid4
from unittest.mock import MagicMock, patch

import pytest

from project.infrastructure.database import collections


@pytest.fixture
def mock_db():
    with patch(
        "project.infrastructure.database.collections.get_connection"
    ) as mock_get_connection:
        connection = MagicMock()
        mock_get_connection.return_value.__enter__.return_value = connection
        yield connection


def test_create_collection(mock_db):
    user_id = uuid4()
    collection_id = uuid4()
    row = {"id": collection_id, "user_id": user_id, "name": "RAG Research"}

    mock_db.execute.return_value.fetchone.return_value = row

    result = collections.create_collection(
        user_id,
        "  RAG Research  ",
        "Research papers about RAG",
    )

    assert result == row

    query, params = mock_db.execute.call_args.args
    assert "INSERT INTO public.paper_collections" in query
    assert params[1:] == (
        user_id,
        "RAG Research",
        "Research papers about RAG",
    )


@pytest.mark.parametrize("name", ["", " ", "   ", "\t"])
def test_create_collection_rejects_empty_name(mock_db, name):
    with pytest.raises(ValueError):
        collections.create_collection(uuid4(), name)

    mock_db.execute.assert_not_called()


def test_create_collection_rejects_non_string_name(mock_db):
    with pytest.raises(ValueError):
        collections.create_collection(uuid4(), None)

    mock_db.execute.assert_not_called()


def test_get_collection_scopes_by_owner(mock_db):
    collection_id = uuid4()
    user_id = uuid4()
    row = {"id": collection_id, "user_id": user_id}

    mock_db.execute.return_value.fetchone.return_value = row

    result = collections.get_collection(collection_id, user_id)

    assert result == row
    query, params = mock_db.execute.call_args.args
    assert "WHERE id = %s AND user_id = %s" in query
    assert params == (collection_id, user_id)


def test_get_collection_returns_none_for_other_user(mock_db):
    mock_db.execute.return_value.fetchone.return_value = None

    result = collections.get_collection(uuid4(), uuid4())

    assert result is None


def test_list_collections(mock_db):
    user_id = uuid4()
    rows = [{"id": uuid4()}, {"id": uuid4()}]
    mock_db.execute.return_value.fetchall.return_value = rows

    result = collections.list_collections(user_id, limit=10, offset=5)

    assert result == rows
    query, params = mock_db.execute.call_args.args
    assert "WHERE user_id = %s" in query
    assert "LIMIT %s OFFSET %s" in query
    assert params == (user_id, 10, 5)


@pytest.mark.parametrize(
    ("limit", "offset"),
    [(0, 0), (-1, 0), (10, -1)],
)
def test_list_collections_rejects_invalid_pagination(
    mock_db, limit, offset
):
    with pytest.raises(ValueError):
        collections.list_collections(uuid4(), limit, offset)

    mock_db.execute.assert_not_called()


def test_update_collection_name(mock_db):
    collection_id = uuid4()
    user_id = uuid4()
    row = {"id": collection_id, "name": "Updated"}

    mock_db.execute.return_value.fetchone.return_value = row

    result = collections.update_collection(
        collection_id,
        user_id,
        name="  Updated  ",
    )

    assert result == row
    query, params = mock_db.execute.call_args.args
    assert "UPDATE public.paper_collections" in query
    assert "WHERE id = %s AND user_id = %s" in query
    assert params == (
        True,
        "Updated",
        False,
        None,
        collection_id,
        user_id,
    )


def test_update_collection_can_clear_description(mock_db):
    collection_id = uuid4()
    user_id = uuid4()
    row = {"id": collection_id, "description": None}

    mock_db.execute.return_value.fetchone.return_value = row

    result = collections.update_collection(
        collection_id,
        user_id,
        description=None,
    )

    assert result == row
    _, params = mock_db.execute.call_args.args
    assert params == (
        False,
        None,
        True,
        None,
        collection_id,
        user_id,
    )


def test_update_collection_rejects_empty_name(mock_db):
    with pytest.raises(ValueError):
        collections.update_collection(
            uuid4(),
            uuid4(),
            name="   ",
        )

    mock_db.execute.assert_not_called()


def test_update_collection_requires_at_least_one_field(mock_db):
    with pytest.raises(ValueError):
        collections.update_collection(uuid4(), uuid4())

    mock_db.execute.assert_not_called()


def test_update_collection_returns_none_for_other_user(mock_db):
    mock_db.execute.return_value.fetchone.return_value = None

    result = collections.update_collection(
        uuid4(),
        uuid4(),
        name="Updated",
    )

    assert result is None


def test_delete_collection_scopes_by_owner(mock_db):
    collection_id = uuid4()
    user_id = uuid4()
    mock_db.execute.return_value.fetchone.return_value = {
        "id": collection_id
    }

    result = collections.delete_collection(collection_id, user_id)

    assert result is True
    query, params = mock_db.execute.call_args.args
    assert "DELETE FROM public.paper_collections" in query
    assert "WHERE id = %s AND user_id = %s" in query
    assert params == (collection_id, user_id)


def test_delete_collection_returns_false_when_not_found(mock_db):
    mock_db.execute.return_value.fetchone.return_value = None

    result = collections.delete_collection(uuid4(), uuid4())

    assert result is False


def test_add_paper_to_collection(mock_db):
    collection_id = uuid4()
    paper_id = uuid4()
    user_id = uuid4()

    collection_cursor = MagicMock()
    collection_cursor.fetchone.return_value = {"id": collection_id}

    paper_cursor = MagicMock()
    paper_cursor.fetchone.return_value = {"id": paper_id}

    insert_cursor = MagicMock()
    insert_cursor.fetchone.return_value = {"paper_id": paper_id}

    mock_db.execute.side_effect = [
        collection_cursor,
        paper_cursor,
        insert_cursor,
    ]

    result = collections.add_paper_to_collection(
        collection_id,
        paper_id,
        user_id,
    )

    assert result is True
    assert mock_db.execute.call_count == 3

    collection_query, collection_params = (
        mock_db.execute.call_args_list[0].args
    )
    assert "FOR UPDATE" in collection_query
    assert collection_params == (collection_id, user_id)

    insert_query, insert_params = mock_db.execute.call_args_list[2].args
    assert "ON CONFLICT (collection_id, paper_id) DO NOTHING" in insert_query
    assert insert_params == (collection_id, paper_id)


def test_add_paper_to_collection_is_idempotent(mock_db):
    collection_id = uuid4()
    paper_id = uuid4()

    collection_cursor = MagicMock()
    collection_cursor.fetchone.return_value = {"id": collection_id}

    paper_cursor = MagicMock()
    paper_cursor.fetchone.return_value = {"id": paper_id}

    insert_cursor = MagicMock()
    insert_cursor.fetchone.return_value = None

    mock_db.execute.side_effect = [
        collection_cursor,
        paper_cursor,
        insert_cursor,
    ]

    result = collections.add_paper_to_collection(
        collection_id,
        paper_id,
        uuid4(),
    )

    assert result is False


def test_add_paper_rejects_collection_not_owned(mock_db):
    collection_cursor = MagicMock()
    collection_cursor.fetchone.return_value = None
    mock_db.execute.return_value = collection_cursor

    with pytest.raises(ValueError, match="Collection does not exist"):
        collections.add_paper_to_collection(
            uuid4(),
            uuid4(),
            uuid4(),
        )

    assert mock_db.execute.call_count == 1


def test_add_paper_rejects_missing_paper(mock_db):
    collection_cursor = MagicMock()
    collection_cursor.fetchone.return_value = {"id": uuid4()}

    paper_cursor = MagicMock()
    paper_cursor.fetchone.return_value = None

    mock_db.execute.side_effect = [
        collection_cursor,
        paper_cursor,
    ]

    with pytest.raises(ValueError, match="Paper does not exist"):
        collections.add_paper_to_collection(
            uuid4(),
            uuid4(),
            uuid4(),
        )

    assert mock_db.execute.call_count == 2


def test_remove_paper_from_collection(mock_db):
    collection_id = uuid4()
    paper_id = uuid4()
    user_id = uuid4()

    mock_db.execute.return_value.fetchone.return_value = {
        "paper_id": paper_id
    }

    result = collections.remove_paper_from_collection(
        collection_id,
        paper_id,
        user_id,
    )

    assert result is True
    query, params = mock_db.execute.call_args.args
    assert "DELETE FROM public.collection_papers AS cp" in query
    assert "pc.user_id = %s" in query
    assert params == (collection_id, user_id, paper_id)


def test_remove_paper_returns_false_when_not_found(mock_db):
    mock_db.execute.return_value.fetchone.return_value = None

    result = collections.remove_paper_from_collection(
        uuid4(),
        uuid4(),
        uuid4(),
    )

    assert result is False


def test_get_collection_papers_scopes_by_owner(mock_db):
    collection_id = uuid4()
    user_id = uuid4()
    rows = [{"id": uuid4(), "title": "Attention Is All You Need"}]

    mock_db.execute.return_value.fetchall.return_value = rows

    result = collections.get_collection_papers(collection_id, user_id)

    assert result == rows
    query, params = mock_db.execute.call_args.args
    assert "JOIN public.paper_collections AS pc" in query
    assert "JOIN public.papers AS p" in query
    assert "WHERE pc.id = %s AND pc.user_id = %s" in query
    assert params == (collection_id, user_id)
