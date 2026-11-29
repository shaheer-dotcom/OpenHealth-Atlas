"""Print how many unique documents have chunks in Qdrant (by parent_id)."""

from __future__ import annotations

from qdrant_client import QdrantClient, models as qmodels

from config import Config


def make_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=Config.QDRANT_URL,
        api_key=Config.QDRANT_API_KEY,
        timeout=Config.QDRANT_TIMEOUT,
        metadata={"Accept-Encoding": "identity"},
    )


def unique_parent_ids(
    client: QdrantClient,
    *,
    doc_type: str | None = None,
) -> set[str]:
    parent_ids: set[str] = set()
    offset = None
    scroll_filter = None
    if doc_type:
        scroll_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="doc_type",
                    match=qmodels.MatchValue(value=doc_type),
                )
            ]
        )

    while True:
        points, offset = client.scroll(
            collection_name=Config.QDRANT_CANADA_COLLECTION,
            scroll_filter=scroll_filter,
            limit=256,
            offset=offset,
            with_payload=["parent_id"],
            with_vectors=False,
        )
        for point in points:
            pid = (point.payload or {}).get("parent_id")
            if pid is not None and str(pid).strip():
                parent_ids.add(str(pid))
        if offset is None:
            break
    return parent_ids


def main() -> None:
    client = make_qdrant_client()
    all_ids = unique_parent_ids(client)
    guideline_ids = unique_parent_ids(client, doc_type="Guideline")
    factsheet_ids = unique_parent_ids(client, doc_type="Factsheet")

    print(f"Collection: {Config.QDRANT_CANADA_COLLECTION}")
    print(f"Unique documents (all): {len(all_ids)}")
    print(f"Unique Guideline documents: {len(guideline_ids)}")
    print(f"Unique Factsheet documents: {len(factsheet_ids)}")


if __name__ == "__main__":
    main()
