class MemoriaError(Exception):
    """Base class for domain errors raised by the service layer."""


class MemoryNotFoundError(MemoriaError):
    def __init__(self, memory_id: str, namespace: str):
        self.memory_id = memory_id
        self.namespace = namespace
        super().__init__(f"Memory with id {memory_id} not found in namespace '{namespace}'")


class MemoryStateError(MemoriaError):
    """The operation is not allowed in the memory's current status."""


class VersionConflictError(MemoryStateError):
    """The memory changed since the version the client last read."""

    def __init__(self, memory_id: str, expected: int, actual: int):
        self.memory_id = memory_id
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"Memory {memory_id} is at version {actual}, not {expected}; re-read it and retry"
        )
