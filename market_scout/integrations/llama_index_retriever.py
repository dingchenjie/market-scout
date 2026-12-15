"""框架互操作：把 market-scout 的本地 FTS 检索暴露成 LlamaIndex ``BaseRetriever``。

这样 LlamaIndex 的 QueryEngine / 评测流程可以直接复用调研过程中已经落库的
证据块（``chunks_fts``），不必把网页内容重新灌进另一套向量库。
"""
from __future__ import annotations

from typing import Any


def to_llama_index_retriever(store: Any, *, run_id: str | None = None, k: int = 4):
    """包装 ``Store.search``，返回可挂到 LlamaIndex QueryEngine 的 Retriever。

    ``run_id`` 为空时跨所有调研任务检索，指定时只查该次运行收集到的证据。
    """
    try:
        from llama_index.core.retrievers import BaseRetriever
        from llama_index.core.schema import NodeWithScore, TextNode
    except ImportError as exc:  # pragma: no cover - 依赖缺失时的明确提示
        raise ImportError(
            "缺少 llama-index-core，请执行: pip install 'market-scout[integrations]'"
        ) from exc

    class MarketScoutRetriever(BaseRetriever):
        def _retrieve(self, query_bundle):  # noqa: ANN001
            rows = store.search(query_bundle.query_str, run_id=run_id, k=k)
            return [
                NodeWithScore(
                    node=TextNode(
                        text=row["text"],
                        metadata={
                            "chunk_id": row["chunk_id"],
                            "source_id": row["source_id"],
                            "url": row["url"],
                            "title": row["title"],
                        },
                    ),
                    score=row["score"],
                )
                for row in rows
            ]

    return MarketScoutRetriever()
