from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from .disk import DiskGeometry


@dataclass(frozen=True)
class IORequest:
    number: int
    sector: int
    kind: Literal['read', 'write']

    def __post_init__(self):
        if type(self.number) is not int or self.number < 0:
            raise ValueError('Invalid request number')
        if self.kind not in ('read', 'write'):
            raise ValueError('Invalid request kind')


class FIFO:
    def __init__(self, geometry: DiskGeometry):
        self.geometry = geometry
        self._queue: deque[IORequest] = deque()

    def submit(self, request: IORequest) -> None:
        self.geometry.track_of(request.sector)
        self._queue.append(request)

    def take(self, head: int) -> IORequest | None:
        return self._queue.popleft() if self._queue else None

    def __len__(self) -> int:
        return len(self._queue)


class LOOK:
    def __init__(self, geometry: DiskGeometry, track_limit: int = 3):
        if type(track_limit) is not int or track_limit <= 0:
            raise ValueError('track_limit must be a positive integer')
        self.geometry = geometry
        self.track_limit = track_limit
        self.direction = 1
        self._queue: list[IORequest] = []
        self._previous: int | None = None
        self._streak = 0

    def submit(self, request: IORequest) -> None:
        self.geometry.track_of(request.sector)
        self._queue.append(request)

    def take(self, head: int) -> IORequest | None:
        if not self._queue:
            return None
        g = self.geometry
        g.seek(head, head)
        same_track = self._previous is not None and g.track_of(self._previous) == head
        candidates = self._queue
        if same_track and self._streak >= self.track_limit:
            other_tracks = [r for r in candidates if g.track_of(r.sector) != head]
            if other_tracks:
                candidates = other_tracks

        if same_track:
            cursor = self._previous
        elif self.direction == 1:
            cursor = head * g.sectors_per_track
        else:
            cursor = (head + 1) * g.sectors_per_track - 1

        ahead = [r for r in candidates if (r.sector - cursor) * self.direction >= 0]
        if ahead:
            chosen = min(ahead, key=lambda r: self.direction * r.sector)
        else:
            low = min(candidates, key=lambda r: r.sector)
            high = max(candidates, key=lambda r: r.sector)
            low_cost = g.seek(head, g.track_of(low.sector)).time_ns
            high_cost = g.seek(head, g.track_of(high.sector)).time_ns

            if low_cost <= high_cost:
                chosen, self.direction = low, 1
            else:
                chosen, self.direction = high, -1

        if self._previous is not None and g.track_of(chosen.sector) == g.track_of(self._previous):
            self._streak += 1
        else:
            self._streak = 1
        self._previous = chosen.sector
        self._queue.remove(chosen)
        return chosen

    def __len__(self) -> int:
        return len(self._queue)


@dataclass
class _Batch:
    requests: list[IORequest] = field(default_factory=list)
    admitted: int = 0


class NLOOK:
    def __init__(self, geometry: DiskGeometry, batch_size: int = 4):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError('batch_size must be a positive integer')
        self.geometry = geometry
        self.batch_size = batch_size
        self._batches: deque[_Batch] = deque()
        self._cursor: int | None = None

    def submit(self, request: IORequest) -> None:
        self.geometry.track_of(request.sector)
        if not self._batches or self._batches[-1].admitted == self.batch_size:
            self._batches.append(_Batch())
        batch = self._batches[-1]
        batch.requests.append(request)
        batch.admitted += 1

    def take(self, head: int) -> IORequest | None:
        if not self._batches:
            return None
        self.geometry.seek(head, head)
        batch = self._batches[0]
        cursor = self._cursor if self._cursor is not None else head * self.geometry.sectors_per_track
        ahead = [r for r in batch.requests if r.sector >= cursor]
        chosen = min(ahead or batch.requests, key=lambda r: r.sector)
        batch.requests.remove(chosen)
        if batch.requests:
            self._cursor = chosen.sector
        else:
            self._batches.popleft()
            self._cursor = None
        return chosen

    def __len__(self) -> int:
        return sum(len(batch.requests) for batch in self._batches)
