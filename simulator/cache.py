from dataclasses import dataclass, field
from typing import Literal

from .disk import DiskGeometry


@dataclass(frozen=True)
class CacheAction:
    kind: Literal['ready', 'read', 'writeback', 'pending', 'wait']
    slot: int | None = None
    sector: int | None = None


@dataclass
class Buffer:
    sector: int | None = None
    target: int | None = None
    state: str = 'free'
    data: bytearray = field(default_factory=bytearray)
    dirty: bool = False
    frequency: int = 0
    last_use: int = 0
    owners: set[int] = field(default_factory=set)
    load_owner: int | None = None


class LFUCache:
    def __init__(self, geometry: DiskGeometry, capacity: int = 10,
                 left_limit: int = 2, middle_limit: int = 3):
        if any(type(n) is not int or n <= 0
               for n in (capacity, left_limit, middle_limit)):
            raise ValueError('Cache limits must be positive integers')
        if left_limit + middle_limit >= capacity:
            raise ValueError('The right segment must have space')
        self.geometry = geometry
        self.left_limit = left_limit
        self.middle_limit = middle_limit
        self._buffers = [Buffer() for _ in range(capacity)]
        self._segments: list[list[int]] = [[], [], []]
        self._clock = 0

    def segments(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(self._buffers[i].sector for i in group)
                     for group in self._segments)

    def frequencies(self) -> dict[int, int]:
        return {self._buffers[i].sector: self._buffers[i].frequency
                for group in self._segments for i in group}

    def check_invariants(self) -> None:
        left, middle, right = self._segments
        members = left + middle + right

        if len(left) > self.left_limit or len(middle) > self.middle_limit:
            raise RuntimeError('Cache segment limit exceeded')

        if len(members) != len(set(members)):
            raise RuntimeError('Buffer belongs to multiple segments')

        resident = {
            i for i, buffer in enumerate(self._buffers)
            if buffer.state in ('ready', 'flushing')
        }

        if set(members) != resident:
            raise RuntimeError('Invalid cache segment membership')

        addresses = []

        for buffer in self._buffers:
            if buffer.sector is not None:
                addresses.append(buffer.sector)

            if buffer.target is not None:
                addresses.append(buffer.target)

            if buffer.state in ('ready', 'flushing'):
                if buffer.frequency < 1:
                    raise RuntimeError('Invalid cache frequency')

                if len(buffer.data) != self.geometry.sector_size:
                    raise RuntimeError('Invalid buffer data size')

            if buffer.load_owner is not None:
                if buffer.load_owner not in buffer.owners:
                    raise RuntimeError('Missing load owner reservation')

            if buffer.state in ('reading', 'evicting'):
                if buffer.load_owner is None:
                    raise RuntimeError('Missing load owner')

        if len(addresses) != len(set(addresses)):
            raise RuntimeError('Duplicate sector reservation')

    def _touch(self, slot: int) -> None:
        buffer = self._buffers[slot]
        for position, group in enumerate(self._segments):
            if slot in group:
                group.remove(slot)
                if position != 0:
                    buffer.frequency += 1
                break
        else:
            buffer.frequency = 1
        self._clock += 1
        buffer.last_use = self._clock
        left, middle, right = self._segments
        left.insert(0, slot)
        if len(left) > self.left_limit:
            middle.insert(0, left.pop())
        if len(middle) > self.middle_limit:
            right.insert(0, middle.pop())

    def _available_slot(self) -> int | None:
        for i, buffer in enumerate(self._buffers):
            if buffer.state == 'free':
                return i
        candidates = [i for i in self._segments[2]
                      if self._buffers[i].state == 'ready'
                      and not self._buffers[i].owners]
        if not candidates:
            return None
        return min(candidates, key=lambda i: (self._buffers[i].frequency,
                                               self._buffers[i].last_use))
    def has_available_slot(self) -> bool:
        return self._available_slot() is not None

    def _start_read(self, slot: int, sector: int,
                    owners: set[int], load_owner: int) -> CacheAction:
        self._buffers[slot] = Buffer(
            sector=sector,
            state='reading',
            owners=owners,
            load_owner=load_owner
        )
        return CacheAction('read', slot, sector)

    def acquire(self, pid: int, sector: int) -> CacheAction:
        self.geometry.track_of(sector)
        if type(pid) is not int or pid < 0:
            raise ValueError('Invalid process number')
        for slot, buffer in enumerate(self._buffers):
            if buffer.state == 'evicting' and buffer.target == sector:
                buffer.owners.add(pid)
                return CacheAction('pending', slot, sector)
            if buffer.sector != sector:
                continue
            if buffer.state == 'ready':
                buffer.owners.add(pid)
                return CacheAction('ready', slot, sector)
            if buffer.state == 'reading':
                buffer.owners.add(pid)
                return CacheAction('pending', slot, sector)
            return CacheAction('wait')

        slot = self._available_slot()
        if slot is None:
            return CacheAction('wait')
        buffer = self._buffers[slot]
        if buffer.state != 'free':
            self._segments[2].remove(slot)
        if buffer.dirty:
            buffer.target = sector
            buffer.state = 'evicting'
            buffer.owners = {pid}
            buffer.load_owner = pid
            return CacheAction('writeback', slot, buffer.sector)
        return self._start_read(slot, sector, {pid}, pid)

    def complete_read(self, slot: int, data: bytes) -> tuple[int, ...]:
        buffer = self._buffers[slot]
        if buffer.state != 'reading':
            raise RuntimeError('No read in progress')
        if len(data) != self.geometry.sector_size:
            raise ValueError('Invalid sector size')
        buffer.data = bytearray(data)
        buffer.state = 'ready'
        self._touch(slot)
        return tuple(sorted(buffer.owners))

    def write_data(self, slot: int) -> bytes:
        buffer = self._buffers[slot]
        if buffer.state not in ('evicting', 'flushing'):
            raise RuntimeError('No write in progress')
        return bytes(buffer.data)

    def complete_write(self, slot: int) -> CacheAction | None:
        buffer = self._buffers[slot]
        if buffer.state == 'evicting':
            return self._start_read(
                slot, buffer.target, buffer.owners, buffer.load_owner
            )
        if buffer.state == 'flushing':
            buffer.state = 'ready'
            buffer.dirty = False
            return None
        raise RuntimeError('No write in progress')

    def _access(self, slot: int, pid: int, offset: int, length: int) -> Buffer:
        buffer = self._buffers[slot]
        if buffer.state != 'ready' or pid not in buffer.owners:
            raise RuntimeError('Process has no ready reservation')
        size = self.geometry.sector_size
        if (type(offset) is not int or type(length) is not int
                or not 0 < length < size or not 0 <= offset <= size - length):
            raise ValueError('Invalid partial-sector range')
        return buffer

    def _finish_access(self, slot: int, pid: int) -> None:
        buffer = self._buffers[slot]
        if buffer.load_owner == pid:
            buffer.load_owner = None
        else:
            self._touch(slot)

        buffer.owners.remove(pid)

    def read(self, slot: int, pid: int, offset: int, length: int) -> bytes:
        buffer = self._access(slot, pid, offset, length)
        result = bytes(buffer.data[offset:offset + length])
        self._finish_access(slot, pid)
        return result

    def write(self, slot: int, pid: int, offset: int, data: bytes) -> None:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError('Data must be bytes or bytearray')
        buffer = self._access(slot, pid, offset, len(data))
        buffer.data[offset:offset + len(data)] = data
        buffer.dirty = True
        self._finish_access(slot, pid)

    def flush_one(self) -> CacheAction | None:
        for slot, buffer in enumerate(self._buffers):
            if buffer.state == 'ready' and buffer.dirty and not buffer.owners:
                buffer.state = 'flushing'
                return CacheAction('writeback', slot, buffer.sector)
        return None
