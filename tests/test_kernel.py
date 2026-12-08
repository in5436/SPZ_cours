import random
import unittest
from dataclasses import replace

from simulator.disk import DiskGeometry
from simulator.kernel import Kernel
from simulator.model import Operation, SystemConfig


def read(sector, offset=0, length=1):
    return Operation('read', sector, offset, length)


def write(sector, data=b'X', offset=0):
    return Operation('write', sector, offset, len(data), data)


class KernelTests(unittest.TestCase):
    def setUp(self):
        # Rotation = 12 ns, average wait = 6 ns, transfer = 3 ns.
        self.config = SystemConfig(
            geometry=DiskGeometry(tracks=12, sectors_per_track=4, sector_size=8,
                                  rpm=5_000_000_000, step_ns=2, edge_ns=4),
            buffers=4, left_limit=1, middle_limit=1, quantum_ns=5,
            read_ns=2, write_ns=3, irq_ns=2, prepare_ns=6, process_ns=4)

    def run_model(self, programs, algorithm='FIFO', initial=None, config=None):
        kernel = Kernel(config or self.config, programs, algorithm, initial)
        result = kernel.run()
        self.assertEqual(result['elapsed_ns'], sum(result[k] for k in
                         ('user_ns', 'syscall_ns', 'irq_ns', 'idle_ns')))
        self.assertEqual(result['operations'], sum(map(len, programs)))
        self.assertEqual(result['operations'], sum(result[k] for k in
                         ('cache_hits', 'cache_misses', 'cache_pending')))
        times = [e['t_ns'] for e in kernel.events]
        self.assertEqual(times, sorted(times))
        return kernel, result

    def test_single_read_and_cache_hit(self):
        _, r = self.run_model([[read(0, 2, 3), read(0, 1, 2)]], initial={0: b'abcdefgh'})
        self.assertEqual(r['elapsed_ns'], 23)  # 2+9+2+4+2+4
        self.assertEqual((r['disk_reads'], r['cache_hits'], r['cache_misses']), (1, 1, 1))
        self.assertEqual([v['data'] for v in r['reads']], ['636465', '6263'])

    def test_partial_write_and_flush(self):
        _, r = self.run_model([[write(0, b'YZ', 3)]], initial={0: b'abcdefgh'})
        self.assertEqual(r['elapsed_ns'], 31)  # 6+3+9+2+9+2
        self.assertEqual(r['disk']['0'], b'abcYZfgh'.hex())
        self.assertEqual((r['disk_reads'], r['disk_writes']), (1, 1))

    def test_irq_interrupts_syscall_even_after_quantum(self):
        cfg = replace(self.config, read_ns=8, quantum_ns=3, process_ns=0)
        # First DMA starts at 8 ns and interrupts the second syscall at 17 ns.
        cfg = replace(cfg, write_ns=15, prepare_ns=0)
        k, r = self.run_model([[read(0)], [write(1)]], config=cfg)
        irq = next(e for e in k.events if e['event'] == 'irq_start' and e['pid'] == 1)
        self.assertEqual((irq['t_ns'], irq['phase'], irq['remaining_ns']), (17, 'syscall', 6))
        self.assertEqual(irq['quantum_left'], -6)
        end = next(e for e in k.events if e['event'] == 'irq_end' and e['request'] == irq['request'])
        self.assertEqual((end['t_ns'], end['quantum_left']), (19, -8))
        resume = next(e for e in k.events if e['event'] == 'cpu' and e['t_ns'] == 19)
        self.assertEqual((resume['pid'], resume['duration_ns']), (1, 6))
        self.assertEqual(r['syscall_ns'], 23)

    def test_irq_at_user_quantum_boundary(self):
        cfg = replace(self.config, quantum_ns=9, prepare_ns=20, process_ns=0)
        k, _ = self.run_model([[read(0)], [write(1)]], config=cfg)
        start = next(e for e in k.events if e['event'] == 'irq_start')
        self.assertEqual((start['t_ns'], start['pid'], start['phase'], start['quantum_left']), (11, 1, 'prepare', 0))
        end = next(e for e in k.events if e['event'] == 'irq_end')
        self.assertEqual(end['quantum_left'], -2)
        q = next(e for e in k.events if e['event'] == 'quantum_end')
        self.assertEqual((q['pid'], q['t_ns']), (1, 13))

    def test_irq_precedes_simultaneous_syscall_completion(self):
        cfg = replace(self.config, prepare_ns=0, write_ns=9, quantum_ns=20)
        k, _ = self.run_model([[read(0)], [write(1)]], config=cfg)
        start = next(e for e in k.events if e['event'] == 'irq_start')
        self.assertEqual((start['t_ns'], start['pid'], start['phase'], start['remaining_ns']),
                         (11, 1, 'syscall', 0))
        access = next(e for e in k.events if e['event'] == 'cache' and e['pid'] == 1)
        self.assertEqual(access['t_ns'], 13)

    def test_round_robin_user_phase(self):
        cfg = replace(self.config, prepare_ns=12, quantum_ns=5)
        k, _ = self.run_model([[write(0)], [write(1)]], config=cfg)
        slices = [(e['pid'], e['duration_ns']) for e in k.events if e['event'] == 'cpu' and e['phase'] == 'prepare']
        self.assertEqual(slices[:5], [(0, 5), (1, 5), (0, 5), (1, 5), (0, 2)])

    def test_merged_reads_and_buffer_pressure(self):
        programs = [[read(0)] for _ in range(4)] + [[read(i)] for i in range(1, 8)]
        for algorithm in ('FIFO', 'LOOK', 'NLOOK'):
            with self.subTest(algorithm=algorithm):
                _, r = self.run_model(programs, algorithm)
                self.assertEqual(r['disk_reads'], 8)
                self.assertEqual(r['cache_pending'], 3)
                self.assertGreater(r['buffer_waits'], 0)

    def test_space_waiters_wake_when_read_opens_right_segment(self):
        cfg = replace(self.config, buffers=3, quantum_ns=3,
                      process_ns=40)

        programs = [[read(i)] for i in range(4)]
        k, _ = self.run_model(programs, config=cfg)

        loaded = next(
            i for i, e in enumerate(k.events)
            if e['event'] == 'cache_loaded' and e['sector'] == 2
        )

        self.assertEqual(k.events[loaded]['segments'][2], (0,))

        irq_end = next(
            i for i in range(loaded + 1, len(k.events))
            if k.events[i]['event'] == 'irq_end'
        )

        self.assertTrue(any(
            e['event'] == 'wake'
            and e['pid'] == 3
            and e['reason'] == 'space'
            for e in k.events[loaded + 1:irq_end]
        ))

    def test_dirty_eviction_reloads_modified_sector(self):
        programs = [[write(0, b'AB', 2), read(1), read(2), read(3), read(4), read(0, 1, 4)]]
        k, r = self.run_model(programs, initial={0: b'12345678'})
        self.assertEqual(r['reads'][-1]['data'], b'2AB5'.hex())
        self.assertEqual(r['disk']['0'], b'12AB5678'.hex())
        commands = [(e['kind'], e['sector']) for e in k.events if e['event'] == 'dma_start']
        self.assertEqual(commands, [('read', 0), ('read', 1), ('read', 2), ('read', 3), ('write', 0), ('read', 4), ('read', 0)])

        evictions = [
            (e['sector'], e['dirty'])
            for e in k.events if e['event'] == 'cache_evict'
        ]
        self.assertEqual(evictions, [(0, True), (1, False)])

        loaded = [
            e for e in k.events if e['event'] == 'cache_loaded'
        ]
        self.assertEqual(len(loaded), r['disk_reads'])

        for event in loaded:
            self.assertEqual(
                event['segments'][0][0], event['sector']
            )
            self.assertEqual(
                event['frequencies'][event['sector']], 1
            )

    def test_no_dma_before_irq_finishes(self):
        k, r = self.run_model([[read(i * 4)] for i in range(6)])
        starts = [e for e in k.events if e['event'] == 'dma_start']
        for previous, following in zip(starts, starts[1:]):
            self.assertGreaterEqual(following['t_ns'], previous['finish_ns'] + self.config.irq_ns)
        self.assertEqual(r['irq_ns'], self.config.irq_ns * r['disk_reads'])

    def test_zero_cpu_durations(self):
        cfg = replace(self.config, read_ns=0, write_ns=0, irq_ns=0, prepare_ns=0, process_ns=0)
        _, r = self.run_model([[write(0), read(0)], []], config=cfg)
        self.assertEqual(r['elapsed_ns'], 18)
        self.assertEqual(r['idle_ns'], 18)

    def test_validation(self):
        with self.assertRaises(ValueError):
            replace(self.config, quantum_ns=0)
        for op in (read(48), read(0, 0, 8), write(0, b'X', 8), Operation('write', 0, 0, 2, b'A')):
            with self.subTest(op=op), self.assertRaises(ValueError):
                Kernel(self.config, [[op]])

    def test_randomized_byte_oracle(self):
        for seed in range(12):
            rng = random.Random(seed)
            initial = {0: b'abcdefgh', 3: b'ABCDEFGH'}
            programs = []
            for _ in range(5):
                program = []
                for _ in range(20):
                    sector, offset, length = rng.randrange(16), rng.randrange(6), rng.randint(1, 2)
                    if rng.random() < .45:
                        program.append(write(sector, rng.randbytes(length), offset))
                    else:
                        program.append(read(sector, offset, length))
                programs.append(program)
            for algorithm in ('FIFO', 'LOOK', 'NLOOK'):
                with self.subTest(seed=seed, algorithm=algorithm):
                    k, result = self.run_model(programs, algorithm, initial)
                    expected = {s: bytearray(d) for s, d in initial.items()}
                    indices = [0] * len(programs)
                    reads = []
                    for e in k.events:
                        if e['event'] != 'access':
                            continue
                        pid = e['pid']
                        self.assertEqual(e['operation'], indices[pid])
                        op = programs[pid][indices[pid]]
                        indices[pid] += 1
                        self.assertEqual((e['kind'], e['sector'], e['offset']), (op.kind, op.sector, op.offset))
                        data = expected.setdefault(op.sector, bytearray(8))
                        span = slice(op.offset, op.offset + op.length)
                        if op.kind == 'write':
                            self.assertEqual(e['data'], op.data.hex())
                            data[span] = op.data
                        else:
                            self.assertEqual(e['data'], data[span].hex())
                            reads.append({'pid': pid, 'operation': e['operation'], 'sector': op.sector,
                                          'offset': op.offset, 'data': data[span].hex()})
                    self.assertEqual(indices, list(map(len, programs)))
                    self.assertEqual(result['reads'], reads)
                    self.assertEqual(result['disk'], {str(s): d.hex() for s, d in expected.items() if any(d)})


if __name__ == '__main__':
    unittest.main()
