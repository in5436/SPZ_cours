from collections import deque
from dataclasses import dataclass

from .cache import CacheAction, LFUCache
from .disk import DiskImage
from .model import Operation, Process, SystemConfig
from .scheduler import FIFO, LOOK, NLOOK, IORequest


@dataclass(frozen=True)
class Transfer:
    request: IORequest
    slot: int
    finish_ns: int


class Kernel:
    def __init__(self, config: SystemConfig, programs: list[list[Operation]],
                 algorithm: str = 'FIFO', initial: dict[int, bytes] | None = None):
        self.config = config
        self.geometry = config.geometry
        self.disk = DiskImage(self.geometry)
        for sector, data in (initial or {}).items():
            self.disk.write(sector, data)
        self.cache = LFUCache(self.geometry, config.buffers,
                              config.left_limit, config.middle_limit)
        factories = {'FIFO': lambda: FIFO(self.geometry),
                     'LOOK': lambda: LOOK(self.geometry, config.track_limit),
                     'NLOOK': lambda: NLOOK(self.geometry, config.batch_size)}
        if algorithm not in factories:
            raise ValueError(f'Unknown scheduler: {algorithm}')
        if not programs:
            raise ValueError('At least one process is required')
        self.algorithm = algorithm
        self.scheduler = factories[algorithm]()
        self.processes = [Process(pid, tuple(program)) for pid, program in enumerate(programs)]
        for process in self.processes:
            for op in process.operations:
                op.validate(self.geometry)
        self.ready = deque(self.processes)
        self.current: Process | None = None
        self.waiting: deque[Process] = deque()
        self.head = config.initial_head
        self.now = 0
        self.active: Transfer | None = None
        self.request_slots: dict[int, int] = {}
        self.next_request = 0
        self.events: list[dict] = []
        self.reads: list[dict] = []
        self.stats = dict(user_ns=0, syscall_ns=0, irq_ns=0, idle_ns=0,
                          dma_ns=0, seek_ns=0, disk_reads=0, disk_writes=0,
                          cache_hits=0, cache_misses=0, cache_pending=0,
                          buffer_waits=0, dispatches=0, operations=0,
                          syscall_latency_ns=0)
        self.finished = 0
        self.flushing = False
        self._ran = False

    def _log(self, event: str, **fields) -> None:
        self.events.append({'t_ns': self.now, 'event': event, **fields})

    def _submit(self, action: CacheAction) -> None:
        if action.kind not in ('read', 'writeback') or action.slot is None or action.sector is None:
            raise RuntimeError('Invalid disk action')
        request = IORequest(self.next_request, action.sector,
                            'read' if action.kind == 'read' else 'write')
        self.next_request += 1
        self.request_slots[request.number] = action.slot
        self.scheduler.submit(request)
        self._log('enqueue', request=request.number, kind=request.kind,
                  sector=request.sector, slot=action.slot, queued=len(self.scheduler))

    def _start_dma(self) -> None:
        if self.active is not None:
            return
        request = self.scheduler.take(self.head)
        if request is None:
            return
        target = self.geometry.track_of(request.sector)
        seek = self.geometry.seek(self.head, target)
        duration = seek.time_ns + self.geometry.sector_io_ns
        self.active = Transfer(request, self.request_slots.pop(request.number), self.now + duration)
        self.stats['seek_ns'] += seek.time_ns
        self.stats['dma_ns'] += duration
        self._log('dma_start', request=request.number, kind=request.kind,
                  sector=request.sector, slot=self.active.slot, head_from=self.head,
                  head_to=target, route=seek.route, seek_ns=seek.time_ns,
                  duration_ns=duration, finish_ns=self.active.finish_ns)
        self.head = target

    def _wake(self, process: Process) -> None:
        if process.blocked is None:
            raise RuntimeError('Process is not blocked')
        reason = process.blocked
        process.blocked = None
        self.ready.append(process)
        self._log('wake', pid=process.pid, reason=reason)

    def _wake_space_waiters(self) -> None:
        while self.waiting:
            self._wake(self.waiting.popleft())

    def _interrupt(self) -> None:
        transfer = self.active
        if transfer is None or transfer.finish_ns != self.now:
            raise RuntimeError('Unexpected disk interrupt')
        request, slot = transfer.request, transfer.slot
        self._log('dma_end', request=request.number, kind=request.kind, sector=request.sector)
        if request.kind == 'read':
            data = self.disk.read(request.sector)
            self.stats['disk_reads'] += 1
        else:
            self.disk.write(request.sector, self.cache.write_data(slot))
            self.stats['disk_writes'] += 1
        owner = self.current
        self._log('irq_start', request=request.number, pid=owner.pid if owner else None,
                  phase=owner.phase if owner else None,
                  remaining_ns=owner.remaining_ns if owner else None,
                  quantum_left=owner.quantum_left if owner else None)
        self.stats['irq_ns'] += self.config.irq_ns
        self.now += self.config.irq_ns
        if owner is not None:
            owner.quantum_left -= self.config.irq_ns
        if request.kind == 'read':
            owners = self.cache.complete_read(slot, data)
            self._log('cache_loaded', sector=request.sector, slot=slot,
                      owners=owners, segments=self.cache.segments(),
                      frequencies=self.cache.frequencies())
            for pid in owners:
                self._wake(self.processes[pid])
            if self.waiting and self.cache.has_available_slot():
                self._wake_space_waiters()
        else:
            action = self.cache.complete_write(slot)
            if action is not None:
                self._submit(action)
            self._wake_space_waiters()
        self._log('irq_end', request=request.number, pid=owner.pid if owner else None,
                  quantum_left=owner.quantum_left if owner else None)
        self.active = None
        self._start_dma()

    def _dispatch(self) -> None:
        self.current = self.ready.popleft()
        self.current.quantum_left = self.config.quantum_ns
        self.stats['dispatches'] += 1
        self._log('dispatch', pid=self.current.pid, phase=self.current.phase,
                  quantum_left=self.current.quantum_left)

    def _yield(self, p: Process) -> None:
        self._log('quantum_end', pid=p.pid, phase=p.phase, quantum_left=p.quantum_left)
        self.ready.append(p)
        self.current = None

    def _next_operation(self, p: Process) -> None:
        if p.index == len(p.operations):
            p.phase = 'done'
            self.finished += 1
            self._log('process_end', pid=p.pid)
            self.current = None
            return
        p.phase = 'prepare' if p.operation.kind == 'write' else 'enter'
        p.remaining_ns = self.config.prepare_ns if p.phase == 'prepare' else 0

    def _enter_syscall(self, p: Process) -> None:
        op = p.operation
        p.phase = 'syscall'
        p.syscall_started = self.now
        p.cache_outcome = None
        p.remaining_ns = self.config.read_ns if op.kind == 'read' else self.config.write_ns
        self._log('syscall_start', pid=p.pid, operation=p.index, kind=op.kind,
                  sector=op.sector, offset=op.offset, length=op.length)

    def _access(self, p: Process) -> None:
        op = p.operation
        previous_frequencies = self.cache.frequencies()
        action = self.cache.acquire(p.pid, op.sector)
        self._log('cache', pid=p.pid, operation=p.index, sector=op.sector,
                  action=action.kind, slot=action.slot)

        if action.kind in ('read', 'writeback'):
            removed = previous_frequencies.keys() - self.cache.frequencies().keys()
            for sector in removed:
                self._log('cache_evict', sector=sector,
                          frequency=previous_frequencies[sector],
                          dirty=action.kind == 'writeback',
                          target=op.sector, slot=action.slot)
        if action.kind == 'ready':
            if p.cache_outcome is None:
                self.stats['cache_hits'] += 1
                p.cache_outcome = 'hit'
            if op.kind == 'read':
                result = self.cache.read(action.slot, p.pid, op.offset, op.length)
                self.reads.append({'pid': p.pid, 'operation': p.index, 'sector': op.sector,
                                   'offset': op.offset, 'data': result.hex()})
            else:
                self.cache.write(action.slot, p.pid, op.offset, op.data)
                result = op.data
            self._log('access', pid=p.pid, operation=p.index, kind=op.kind,
                      sector=op.sector, offset=op.offset, data=result.hex(),
                      segments=self.cache.segments(), frequencies=self.cache.frequencies())
            latency = self.now - p.syscall_started
            self.stats['syscall_latency_ns'] += latency
            self.stats['operations'] += 1
            self._log('syscall_end', pid=p.pid, operation=p.index, latency_ns=latency,
                      cache_outcome=p.cache_outcome)
            p.syscall_started = None
            self._wake_space_waiters()
            if op.kind == 'read':
                p.phase, p.remaining_ns = 'process', self.config.process_ns
            else:
                p.index += 1
                p.phase = 'next'
            return
        if action.kind in ('read', 'writeback'):
            self.stats['cache_misses'] += 1
            p.cache_outcome = 'miss'
            self._submit(action)
            p.blocked = 'io'
        elif action.kind == 'pending':
            self.stats['cache_pending'] += 1
            p.cache_outcome = 'pending'
            p.blocked = 'io'
        else:
            self.stats['buffer_waits'] += 1
            p.blocked = 'space'
            self.waiting.append(p)
        self._log('block', pid=p.pid, reason=p.blocked, sector=op.sector)
        self.current = None
        self._start_dma()

    def _advance_cpu(self, p: Process) -> None:
        user = p.phase in ('prepare', 'process')
        duration = min(p.remaining_ns, p.quantum_left) if user else p.remaining_ns
        if self.active is not None:
            duration = min(duration, self.active.finish_ns - self.now)
        if duration <= 0:
            raise RuntimeError('CPU failed to advance')
        self._log('cpu', pid=p.pid, phase=p.phase, duration_ns=duration,
                  remaining_ns=p.remaining_ns, quantum_left=p.quantum_left)
        self.stats['user_ns' if user else 'syscall_ns'] += duration
        p.remaining_ns -= duration
        p.quantum_left -= duration
        self.now += duration

    def run(self) -> dict:
        if self._ran:
            raise RuntimeError('A kernel instance can only run once')
        self._ran = True
        self._log('start', algorithm=self.algorithm, processes=len(self.processes))
        while True:
            self.cache.check_invariants()

            if self.active is not None and self.active.finish_ns == self.now:
                self._interrupt()
                continue
            if self.finished == len(self.processes) and not self.flushing:
                self.flushing = True
                self._log('flush_start')
                while (action := self.cache.flush_one()) is not None:
                    self._submit(action)
                self._start_dma()
            if self.flushing and self.active is None and not len(self.scheduler):
                break
            if self.current is None:
                if self.ready:
                    self._dispatch()
                elif self.active is not None:
                    duration = self.active.finish_ns - self.now
                    self._log('idle', duration_ns=duration)
                    self.stats['idle_ns'] += duration
                    self.now += duration
                    continue
                else:
                    raise RuntimeError('Deadlock: unfinished processes with no ready process or DMA')
            p = self.current
            if p.phase == 'next':
                self._next_operation(p)
            elif p.phase == 'access':
                self._access(p)
            elif p.phase == 'syscall' and p.remaining_ns == 0:
                p.phase = 'access'
            elif p.phase == 'prepare' and p.remaining_ns == 0:
                p.phase = 'enter'
            elif p.phase == 'process' and p.remaining_ns == 0:
                p.index += 1
                p.phase = 'next'
            elif p.phase != 'syscall' and p.quantum_left <= 0:
                self._yield(p)
            elif p.phase == 'enter':
                self._enter_syscall(p)
            else:
                self._advance_cpu(p)
        self._log('end')
        if sum(self.stats[k] for k in ('user_ns', 'syscall_ns', 'irq_ns', 'idle_ns')) != self.now:
            raise RuntimeError('Invalid CPU time accounting')
        if self.stats['operations'] != sum(len(p.operations) for p in self.processes):
            raise RuntimeError('Missing operations')
        if sum(self.stats[k] for k in ('cache_hits', 'cache_misses', 'cache_pending')) != self.stats['operations']:
            raise RuntimeError('Invalid cache accounting')
        return {'algorithm': self.algorithm, 'elapsed_ns': self.now, **self.stats,
                'reads': self.reads, 'disk': {str(s): d.hex() for s, d in sorted(self.disk.snapshot().items())}}
