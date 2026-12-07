import unittest
from fractions import Fraction
from math import ceil
from random import Random

from experiments import cases
from simulator.disk import DiskGeometry
from simulator.kernel import Kernel
from simulator.model import Operation, SystemConfig


class AuditTests(unittest.TestCase):
    def test_geometry_exhaustive(self):
        g = DiskGeometry(tracks=27, sectors_per_track=11, rpm=4321,
                         step_ns=73, edge_ns=299)
        rotation = Fraction(60_000_000_000, 4321)
        for start in range(27):
            for end in range(27):
                costs = (73 * abs(end - start), 299 + 73 * end,
                         299 + 73 * (26 - end))
                self.assertEqual(g.seek(start, end).time_ns, min(costs))
                self.assertEqual(g.command_time_ns(start, end * 11 + 10),
                                 ceil(min(costs) + rotation / 2 + rotation / 11))

    def check_trace(self, kernel, result):
        cfg = kernel.config
        previous_time = 0
        owner = None
        budget = 0
        queued = {}
        active = None
        irq = None
        cpu_total = {'user_ns': 0, 'syscall_ns': 0, 'idle_ns': 0, 'irq_ns': 0}
        disk_counts = {'read': 0, 'write': 0}
        heads = cfg.initial_head
        for e in kernel.events:
            t, event = e['t_ns'], e['event']
            self.assertGreaterEqual(t, previous_time)
            previous_time = t
            if event == 'dispatch':
                self.assertIsNone(owner)
                owner, budget = e['pid'], cfg.quantum_ns
                self.assertEqual(e['quantum_left'], budget)
            elif event in ('block', 'process_end', 'quantum_end'):
                self.assertEqual(e['pid'], owner)
                if event == 'quantum_end':
                    self.assertLessEqual(budget, 0)
                    self.assertEqual(e['quantum_left'], budget)
                owner = None
            elif event == 'cpu':
                self.assertEqual(e['pid'], owner)
                self.assertEqual(e['quantum_left'], budget)
                duration = e['duration_ns']
                self.assertGreater(duration, 0)
                self.assertLessEqual(duration, e['remaining_ns'])
                if e['phase'] != 'syscall':
                    self.assertLessEqual(duration, budget)
                cpu_total['syscall_ns' if e['phase'] == 'syscall' else 'user_ns'] += duration
                budget -= duration
                if active is not None:
                    self.assertLessEqual(t + duration, active['finish_ns'])
            elif event == 'idle':
                self.assertIsNone(owner)
                self.assertIsNotNone(active)
                self.assertEqual(t + e['duration_ns'], active['finish_ns'])
                cpu_total['idle_ns'] += e['duration_ns']
            elif event == 'enqueue':
                self.assertNotIn(e['request'], queued)
                queued[e['request']] = e
                self.assertEqual(e['queued'], len(queued))
            elif event == 'dma_start':
                self.assertIsNone(active)
                self.assertIsNone(irq)
                if kernel.algorithm == 'FIFO':
                    self.assertEqual(e['request'], next(iter(queued)))
                submitted = queued.pop(e['request'])
                self.assertEqual((e['sector'], e['kind'], e['slot']),
                                 (submitted['sector'], submitted['kind'], submitted['slot']))
                self.assertEqual(e['head_from'], heads)
                heads = e['sector'] // cfg.geometry.sectors_per_track
                self.assertEqual(e['head_to'], heads)
                self.assertEqual(e['finish_ns'], t + e['duration_ns'])
                active = e
            elif event == 'dma_end':
                self.assertIsNotNone(active)
                self.assertEqual((e['request'], t), (active['request'], active['finish_ns']))
                disk_counts[e['kind']] += 1
            elif event == 'irq_start':
                self.assertIsNone(irq)
                self.assertEqual(e['request'], active['request'])
                self.assertEqual(e['pid'], owner)
                self.assertEqual(e['quantum_left'], budget if owner is not None else None)
                irq = e
            elif event == 'irq_end':
                self.assertEqual((e['request'], e['pid'], t),
                                 (irq['request'], owner, irq['t_ns'] + cfg.irq_ns))
                if owner is not None:
                    budget -= cfg.irq_ns
                self.assertEqual(e['quantum_left'], budget if owner is not None else None)
                cpu_total['irq_ns'] += cfg.irq_ns
                irq = active = None
        self.assertIsNone(owner)
        self.assertIsNone(active)
        self.assertIsNone(irq)
        self.assertFalse(queued)
        self.assertEqual(sum(cpu_total.values()), result['elapsed_ns'])
        for name, value in cpu_total.items():
            self.assertEqual(value, result[name])
        self.assertEqual(disk_counts['read'], result['disk_reads'])
        self.assertEqual(disk_counts['write'], result['disk_writes'])

    def test_event_accounting_under_pressure(self):
        for seed in range(4):
            rng = Random(seed + 3612)
            cfg = SystemConfig(geometry=DiskGeometry(tracks=20, sectors_per_track=5,
                               sector_size=8, rpm=600_000_000, step_ns=3, edge_ns=5),
                               buffers=5, left_limit=2, middle_limit=1,
                               quantum_ns=7, read_ns=13, write_ns=17, irq_ns=4,
                               prepare_ns=19, process_ns=23)
            programs = []
            for pid in range(9):
                ops = []
                for i in range(12):
                    sector = rng.randrange(18)
                    if (i + pid) % 3 == 0:
                        ops.append(Operation('write', sector, 2, 2, bytes((pid, i))))
                    else:
                        ops.append(Operation('read', sector, 1, 4))
                programs.append(ops)
            for algorithm in ('FIFO', 'LOOK', 'NLOOK'):
                with self.subTest(seed=seed, algorithm=algorithm):
                    kernel = Kernel(cfg, programs, algorithm)
                    result = kernel.run()
                    self.check_trace(kernel, result)
                    self.assertGreater(result['buffer_waits'], 0)

    def test_experiment_cases_have_valid_operations(self):
        for group, name, raw, algorithms in cases():
            with self.subTest(group=group, name=name):
                config = SystemConfig(geometry=DiskGeometry(**raw.get('disk', {})),
                                      **raw.get('system', {}))
                for process in raw['processes']:
                    for entry in process:
                        fields = entry.copy()
                        if 'data' in fields:
                            fields['data'] = bytes.fromhex(fields['data'])
                        Operation(**fields).validate(config.geometry)
                self.assertTrue(algorithms)


if __name__ == '__main__':
    unittest.main()
