"""Print chunk counts by doc_type (Guideline / Factsheet)."""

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


def count_for(client: QdrantClient, doc_type: str) -> int:
    result = client.count(
        collection_name=Config.QDRANT_CANADA_COLLECTION,
        count_filter=qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="doc_type",
                    match=qmodels.MatchValue(value=doc_type),
                )
            ]
        ),
        exact=True,
    )
    return result.count


def main() -> None:
    client = make_qdrant_client()
    guidelines = count_for(client, "Guideline")
    factsheets = count_for(client, "Factsheet")
    print(f"Collection: {Config.QDRANT_CANADA_COLLECTION}")
    print(f"Guideline chunks: {guidelines}")
    print(f"Factsheet chunks: {factsheets}")
    print(f"Total (Guideline + Factsheet): {guidelines + factsheets}")


if __name__ == "__main__":
    main()
