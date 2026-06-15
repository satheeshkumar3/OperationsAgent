from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class RankedChunk:
    source: str
    text:   str
    score:  float   # relevance score — higher is more relevant


class Reranker(ABC):
    """Contract every reranker backend must satisfy.

    Takes a query + list of candidate chunks, returns them sorted by
    descending relevance score. Must never raise — return the original
    order on any failure.
    """

    @abstractmethod
    async def rerank(
        self,
        query:  str,
        chunks: list[RankedChunk],
    ) -> list[RankedChunk]:
        """Return *chunks* sorted by descending relevance to *query*."""

    @property
    def name(self) -> str:
        return self.__class__.__name__
