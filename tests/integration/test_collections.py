from uuid import UUID

import psycopg
import pytest

from project.infrastructure.database import collections


def test_collection_crud(integration_user):
    user_id = integration_user()

    created = collections.create_collection(
        user_id,
        "  RAG Research  ",
        "Research papers about retrieval-augmented generation",
    )

    collection_id = created["id"]

    assert isinstance(collection_id, UUID)
    assert created["user_id"] == user_id
    assert created["name"] == "RAG Research"
    assert created["description"] == (
        "Research papers about retrieval-augmented generation"
    )

    fetched = collections.get_collection(collection_id, user_id)
    assert fetched is not None
    assert fetched["id"] == collection_id

    listed = collections.list_collections(user_id)
    assert any(item["id"] == collection_id for item in listed)

    updated = collections.update_collection(
        collection_id,
        user_id,
        name="  Updated Research  ",
        description=None,
    )

    assert updated is not None
    assert updated["name"] == "Updated Research"
    assert updated["description"] is None

    assert collections.delete_collection(collection_id, user_id) is True
    assert collections.get_collection(collection_id, user_id) is None
    assert collections.delete_collection(collection_id, user_id) is False


def test_collection_name_uniqueness_is_case_and_whitespace_insensitive(
    integration_user,
):
    user_id = integration_user()

    collections.create_collection(user_id, "RAG Research")

    with pytest.raises(psycopg.errors.UniqueViolation):
        collections.create_collection(user_id, "  rag research  ")


def test_collection_names_are_unique_per_user(integration_user):
    first_user = integration_user()
    second_user = integration_user()

    first = collections.create_collection(first_user, "Research")
    second = collections.create_collection(second_user, "Research")

    assert first["id"] != second["id"]
    assert first["user_id"] == first_user
    assert second["user_id"] == second_user


def test_collection_operations_are_isolated_by_owner(integration_user):
    owner_id = integration_user()
    other_user_id = integration_user()

    collection = collections.create_collection(
        owner_id,
        "Private Research",
        "Owned by the first user",
    )
    collection_id = collection["id"]

    assert collections.get_collection(collection_id, other_user_id) is None

    assert all(
        item["id"] != collection_id
        for item in collections.list_collections(other_user_id)
    )

    assert (
        collections.update_collection(
            collection_id,
            other_user_id,
            name="Unauthorized Update",
        )
        is None
    )

    assert collections.delete_collection(collection_id, other_user_id) is False

    with pytest.raises(ValueError, match="Collection does not exist"):
        collections.add_paper_to_collection(
            collection_id,
            UUID("00000000-0000-0000-0000-000000000001"),
            other_user_id,
        )

    assert collections.get_collection(collection_id, owner_id) is not None


def test_paper_can_belong_to_multiple_collections(
    integration_user,
    integration_paper,
):
    user_id = integration_user()
    paper_id, _ = integration_paper()

    first = collections.create_collection(user_id, "Collection One")
    second = collections.create_collection(user_id, "Collection Two")

    assert collections.add_paper_to_collection(
        first["id"], paper_id, user_id
    ) is True

    assert collections.add_paper_to_collection(
        second["id"], paper_id, user_id
    ) is True

    first_papers = collections.get_collection_papers(first["id"], user_id)
    second_papers = collections.get_collection_papers(second["id"], user_id)

    assert [paper["id"] for paper in first_papers] == [paper_id]
    assert [paper["id"] for paper in second_papers] == [paper_id]

    # Adding the same paper again is idempotent.
    assert collections.add_paper_to_collection(
        first["id"], paper_id, user_id
    ) is False

    assert len(collections.get_collection_papers(first["id"], user_id)) == 1


def test_add_paper_rejects_missing_paper(
    integration_user,
):
    user_id = integration_user()
    collection = collections.create_collection(user_id, "Research")

    with pytest.raises(ValueError, match="Paper does not exist"):
        collections.add_paper_to_collection(
            collection["id"],
            UUID("00000000-0000-0000-0000-000000000001"),
            user_id,
        )


def test_remove_paper_from_collection(
    integration_user,
    integration_paper,
):
    user_id = integration_user()
    paper_id, _ = integration_paper()

    collection = collections.create_collection(user_id, "Research")
    collection_id = collection["id"]

    assert collections.add_paper_to_collection(
        collection_id, paper_id, user_id
    ) is True

    assert collections.remove_paper_from_collection(
        collection_id, paper_id, user_id
    ) is True

    assert collections.remove_paper_from_collection(
        collection_id, paper_id, user_id
    ) is False

    assert collections.get_collection_papers(collection_id, user_id) == []


def test_removing_paper_from_another_users_collection_is_blocked(
    integration_user,
    integration_paper,
):
    owner_id = integration_user()
    other_user_id = integration_user()
    paper_id, _ = integration_paper()

    collection = collections.create_collection(owner_id, "Private Research")

    collections.add_paper_to_collection(
        collection["id"], paper_id, owner_id
    )

    assert collections.remove_paper_from_collection(
        collection["id"], paper_id, other_user_id
    ) is False

    assert [
        paper["id"]
        for paper in collections.get_collection_papers(
            collection["id"], owner_id
        )
    ] == [paper_id]


def test_deleting_collection_preserves_registered_paper(
    integration_user,
    integration_paper,
    integration_collection_database,
):
    user_id = integration_user()
    paper_id, _ = integration_paper()

    collection = collections.create_collection(user_id, "Research")

    collections.add_paper_to_collection(
        collection["id"], paper_id, user_id
    )

    assert collections.delete_collection(
        collection["id"], user_id
    ) is True

    with psycopg.connect(integration_collection_database) as connection:
        paper = connection.execute(
            "SELECT id FROM public.papers WHERE id = %s",
            (paper_id,),
        ).fetchone()

        association = connection.execute(
            """
            SELECT collection_id
            FROM public.collection_papers
            WHERE paper_id = %s
            """,
            (paper_id,),
        ).fetchone()

    assert paper is not None
    assert association is None


def test_deleting_paper_cascades_collection_associations(
    integration_user,
    integration_paper,
    integration_collection_database,
):
    user_id = integration_user()
    paper_id, _ = integration_paper()

    collection = collections.create_collection(user_id, "Research")

    collections.add_paper_to_collection(
        collection["id"], paper_id, user_id
    )

    with psycopg.connect(integration_collection_database) as connection:
        connection.execute(
            "DELETE FROM public.papers WHERE id = %s",
            (paper_id,),
        )

        remaining = connection.execute(
            """
            SELECT collection_id
            FROM public.collection_papers
            WHERE paper_id = %s
            """,
            (paper_id,),
        ).fetchall()

    assert remaining == []
    assert collections.get_collection(collection["id"], user_id) is not None
    assert collections.get_collection_papers(
        collection["id"], user_id
    ) == []
