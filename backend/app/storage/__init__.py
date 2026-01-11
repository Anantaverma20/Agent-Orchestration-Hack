"""Storage abstractions for datasets and MongoDB."""

from .local_store import LocalStore
from .mongo_store import MongoStore

__all__ = ["LocalStore", "MongoStore"]

