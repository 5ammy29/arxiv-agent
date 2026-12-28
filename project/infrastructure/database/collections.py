from typing import Any
from uuid import UUID, uuid4

from project.infrastructure.database.connection import get_connection


_UNSET = object()


def _normalize_name(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("Collection name must be a string.")

    name = name.strip()

    if not name:
        raise ValueError("Collection name cannot be empty.")

    return name


def create_collection(
    user_id: UUID,
    name: str,
    description: str | None = None,
) -> dict[str, Any]:
    name = _normalize_name(name)
    collection_id = uuid4()

    with get_connection() as connection:
        row = connection.execute(
            """
            INSERT INTO public.paper_collections (
                id, user_id, name, description
            )
            VALUES (%s, %s, %s, %s)
            RETURNING *
            """,
            (collection_id, user_id, name, description),
        ).fetchone()

    return dict(row)


def get_collection(
    collection_id: UUID,
    user_id: UUID,
) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            """
            SELECT *
            FROM public.paper_collections
            WHERE id = %s AND user_id = %s
            """,
            (collection_id, user_id),
        ).fetchone()

    return dict(row) if row is not None else None


def list_collections(
    user_id: UUID,
    limit: int = 20,
    offset: int = 0,
) -> list[dict[str, Any]]:
    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
        or not isinstance(offset, int)
        or isinstance(offset, bool)
        or offset < 0
    ):
        raise ValueError("Limit must be a positive integer and offset a non-negative integer.")

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM public.paper_collections
            WHERE user_id = %s
            ORDER BY updated_at DESC
            LIMIT %s OFFSET %s
            """,
            (user_id, limit, offset),
        ).fetchall()

    return [dict(row) for row in rows]


def update_collection(
    collection_id: UUID,
    user_id: UUID,
    *,
    name: str | object = _UNSET,
    description: str | None | object = _UNSET,
) -> dict[str, Any] | None:
    if name is _UNSET and description is _UNSET:
        raise ValueError("At least one collection field must be provided.")

    if name is not _UNSET:
        name = _normalize_name(name)

    with get_connection() as connection:
        row = connection.execute(
            """
            UPDATE public.paper_collections
            SET
                name = CASE WHEN %s THEN %s ELSE name END,
                description = CASE WHEN %s THEN %s ELSE description END,
                updated_at = NOW()
            WHERE id = %s AND user_id = %s
            RETURNING *
            """,
            (
                name is not _UNSET,
                name if name is not _UNSET else None,
                description is not _UNSET,
                description if description is not _UNSET else None,
                collection_id,
                user_id,
            ),
        ).fetchone()

    return dict(row) if row is not None else None


def delete_collection(
    collection_id: UUID,
    user_id: UUID,
) -> bool:
    with get_connection() as connection:
        row = connection.execute(
            """
            DELETE FROM public.paper_collections
            WHERE id = %s AND user_id = %s
            RETURNING id
            """,
            (collection_id, user_id),
        ).fetchone()

    return row is not None


def add_paper_to_collection(
    collection_id: UUID,
    paper_id: UUID,
    user_id: UUID,
) -> bool:
    with get_connection() as connection:
        collection = connection.execute(
            """
            SELECT id
            FROM public.paper_collections
            WHERE id = %s AND user_id = %s
            FOR UPDATE
            """,
            (collection_id, user_id),
        ).fetchone()

        if collection is None:
            raise ValueError("Collection does not exist.")

        paper = connection.execute(
            """
            SELECT id
            FROM public.papers
            WHERE id = %s
            """,
            (paper_id,),
        ).fetchone()

        if paper is None:
            raise ValueError("Paper does not exist.")

        row = connection.execute(
            """
            INSERT INTO public.collection_papers (
                collection_id, paper_id
            )
            VALUES (%s, %s)
            ON CONFLICT (collection_id, paper_id) DO NOTHING
            RETURNING paper_id
            """,
            (collection_id, paper_id),
        ).fetchone()

    return row is not None


def remove_paper_from_collection(
    collection_id: UUID,
    paper_id: UUID,
    user_id: UUID,
) -> bool:
    with get_connection() as connection:
        row = connection.execute(
            """
            DELETE FROM public.collection_papers AS cp
            USING public.paper_collections AS pc
            WHERE cp.collection_id = pc.id
                AND pc.id = %s
                AND pc.user_id = %s
                AND cp.paper_id = %s
            RETURNING cp.paper_id
            """,
            (collection_id, user_id, paper_id),
        ).fetchone()

    return row is not None


def get_collection_papers(
    collection_id: UUID,
    user_id: UUID,
) -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                p.*,
                cp.added_at
            FROM public.collection_papers AS cp
            JOIN public.paper_collections AS pc
                ON pc.id = cp.collection_id
            JOIN public.papers AS p
                ON p.id = cp.paper_id
            WHERE pc.id = %s AND pc.user_id = %s
            ORDER BY cp.added_at DESC
            """,
            (collection_id, user_id),
        ).fetchall()

    return [dict(row) for row in rows]
