"""Select a raw source without changing the downstream event interface."""

from src.data.sources.base import Source
from src.data.sources.synthetic import SyntheticSource


def create_source(name: str, **options) -> Source:
    if name == "synthetic":
        return SyntheticSource(**options)
    if name == "xes3g5m":
        from src.data.sources.xes3g5m import XESSource
        return XESSource(**options)
    raise ValueError(f"unknown source: {name!r}")


__all__ = ("Source", "SyntheticSource", "create_source")
