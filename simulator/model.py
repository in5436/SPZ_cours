from dataclasses import dataclass, field
from typing import Literal

from .disk import DiskGeometry


@dataclass(frozen=True)
class Operation:
    kind: Literal['read', 'write']
    sector: int
    offset: int
    length: int
    data: bytes = b''

    def validate(self, geometry: DiskGeometry) -> None:
        geometry.track_of(self.sector)
        if self.kind not in ('read', 'write'):
            raise ValueError('Unknown operation')
        if (type(self.offset) is not int or type(self.length) is not int
                or not 0 < self.length < geometry.sector_size
                or not 0 <= self.offset <= geometry.sector_size - self.length):
            raise ValueError('Invalid partial-sector range')
        if not isinstance(self.data, bytes):
            raise ValueError('Operation data must be bytes')
        if self.kind == 'write' and len(self.data) != self.length:
            raise ValueError('Write length does not match data')
        if self.kind == 'read' and self.data:
            raise ValueError('Read operation cannot contain data')


@dataclass(frozen=True)
class SystemConfig:
    geometry: DiskGeometry = field(default_factory=DiskGeometry)
    buffers: int = 10
    left_limit: int = 2
    middle_limit: int = 3
    track_limit: int = 3
    batch_size: int = 4
    quantum_ns: int = 20_000_000
    read_ns: int = 150_000
    write_ns: int = 150_000
    irq_ns: int = 50_000
    prepare_ns: int = 7_000_000
    process_ns: int = 7_000_000
    initial_head: int = 0

    def __post_init__(self):
        for name in ('buffers', 'left_limit', 'middle_limit', 'track_limit',
                     'batch_size', 'quantum_ns'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        if self.left_limit + self.middle_limit >= self.buffers:
            raise ValueError('The right segment must have space')
        for name in ('read_ns', 'write_ns', 'irq_ns', 'prepare_ns', 'process_ns'):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f'{name} must be a non-negative integer')
        self.geometry.seek(self.initial_head, self.initial_head)


@dataclass
class Process:
    pid: int
    operations: tuple[Operation, ...]
    index: int = 0
    phase: str = 'next'
    remaining_ns: int = 0
    quantum_left: int = 0
    blocked: str | None = None
    syscall_started: int | None = None
    cache_outcome: str | None = None

    @property
    def operation(self) -> Operation:
        return self.operations[self.index]
