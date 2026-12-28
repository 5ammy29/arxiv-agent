from __future__ import annotations

from typing import Any
from uuid import UUID

from project.infrastructure.database import collections


class CollectionManagementService:
    """Application service for managing user-owned paper collections."""

    def create(
        self,
        user_id: UUID,
        name: str,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Create a collection for a user."""
        return collections.create_collection(user_id, name, description)

    def get(
        self,
        collection_id: UUID,
        user_id: UUID,
    ) -> dict[str, Any] | None:
        """Get a collection owned by the user."""
        return collections.get_collection(collection_id, user_id)

    def list_collections(
        self,
        user_id: UUID,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List the user's collections."""
        return collections.list_collections(user_id, limit, offset)

    def update(
        self,
        collection_id: UUID,
        user_id: UUID,
        *,
        name: str | object = collections._UNSET,
        description: str | None | object = collections._UNSET,
    ) -> dict[str, Any] | None:
        """Update metadata for a user-owned collection."""
        return collections.update_collection(
            collection_id,
            user_id,
            name=name,
            description=description,
        )

    def delete(
        self,
        collection_id: UUID,
        user_id: UUID,
    ) -> bool:
        """Delete a user-owned collection."""
        return collections.delete_collection(collection_id, user_id)

    def add_paper(
        self,
        collection_id: UUID,
        paper_id: UUID,
        user_id: UUID,
    ) -> bool:
        """Add an existing registered paper to a collection."""
        return collections.add_paper_to_collection(
            collection_id,
            paper_id,
            user_id,
        )

    def remove_paper(
        self,
        collection_id: UUID,
        paper_id: UUID,
        user_id: UUID,
    ) -> bool:
        """Remove a paper association without deleting the paper."""
        return collections.remove_paper_from_collection(
            collection_id,
            paper_id,
            user_id,
        )

    def list_papers(
        self,
        collection_id: UUID,
        user_id: UUID,
    ) -> list[dict[str, Any]]:
        """List papers associated with a collection."""
        return collections.get_collection_papers(collection_id, user_id)
