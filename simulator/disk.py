from dataclasses import dataclass


@dataclass(frozen=True)
class Seek:
    route: str
    time_ns: int


@dataclass(frozen=True)
class DiskGeometry:
    tracks: int = 10_000
    sectors_per_track: int = 500
    sector_size: int = 512
    rpm: int = 7500
    step_ns: int = 500_000
    edge_ns: int = 10_000_000

    def __post_init__(self):
        for name in ('tracks', 'sectors_per_track', 'sector_size', 'rpm'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('step_ns', 'edge_ns'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a non-negative integer')

    @property
    def capacity(self) -> int:
        return self.tracks * self.sectors_per_track

    def track_of(self, sector: int) -> int:
        if type(sector) is not int or not 0 <= sector < self.capacity:
            raise ValueError(f'Invalid sector: {sector}')
        return sector // self.sectors_per_track

    def seek(self, head: int, target: int) -> Seek:
        for track in (head, target):
            if type(track) is not int or not 0 <= track < self.tracks:
                raise ValueError(f'Invalid track: {track}')
        direct = abs(head - target) * self.step_ns
        first = self.edge_ns + target * self.step_ns
        last = self.edge_ns + (self.tracks - 1 - target) * self.step_ns
        return min((Seek('direct', direct), Seek('first_edge', first),
                    Seek('last_edge', last)), key=lambda move: move.time_ns)

    @property
    def sector_io_ns(self) -> int:
        numerator = 60_000_000_000 * (self.sectors_per_track + 2)
        denominator = 2 * self.rpm * self.sectors_per_track
        return (numerator + denominator - 1) // denominator

    def command_time_ns(self, head: int, sector: int) -> int:
        return self.seek(head, self.track_of(sector)).time_ns + self.sector_io_ns


class DiskImage:
    def __init__(self, geometry: DiskGeometry):
        self.geometry = geometry
        self._data: dict[int, bytes] = {}
        self._empty_sector = bytes(geometry.sector_size)

    def read(self, sector: int) -> bytes:
        self.geometry.track_of(sector)
        return self._data.get(sector, self._empty_sector)

    def write(self, sector: int, data: bytes | bytearray) -> None:
        self.geometry.track_of(sector)
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError('Sector data must be bytes or bytearray')
        if len(data) != self.geometry.sector_size:
            raise ValueError('A disk command transfers exactly one sector')
        value = bytes(data)
        if value == self._empty_sector:
            self._data.pop(sector, None)
        else:
            self._data[sector] = value

    def snapshot(self) -> dict[int, bytes]:
        return self._data.copy()
