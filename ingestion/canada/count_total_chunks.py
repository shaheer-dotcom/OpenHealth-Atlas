"""Print total chunk (point) count in the Canada Qdrant collection."""

from __future__ import annotations

from qdrant_client import QdrantClient

from config import Config


def make_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=Config.QDRANT_URL,
        api_key=Config.QDRANT_API_KEY,
        timeout=Config.QDRANT_TIMEOUT,
        metadata={"Accept-Encoding": "identity"},
    )


def main() -> None:
    client = make_qdrant_client()
    result = client.count(
        collection_name=Config.QDRANT_CANADA_COLLECTION,
        exact=True,
    )
    print(f"Collection: {Config.QDRANT_CANADA_COLLECTION}")
    print(f"Total chunks: {result.count}")


if __name__ == "__main__":
    main()
