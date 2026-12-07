import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from main import load_scenario
from simulator.kernel import Kernel


ROOT = Path(__file__).resolve().parents[1]


class ScenarioTests(unittest.TestCase):
    def test_demo_with_slow_disk_and_long_cpu_phases(self):
        config, programs, initial = load_scenario(ROOT / 'scenarios' / 'demo.json')
        cfg = replace(config, geometry=replace(config.geometry, rpm=750),
                      read_ns=30_000_000, write_ns=45_000_000,
                      prepare_ns=55_000_000, process_ns=60_000_000)
        for algorithm in ('FIFO', 'LOOK', 'NLOOK'):
            with self.subTest(algorithm=algorithm):
                kernel = Kernel(cfg, programs, algorithm, initial)
                result = kernel.run()
                self.assertEqual(result['operations'], 16)
                phases = {e['phase'] for e in kernel.events if e['event'] == 'irq_start'}
                self.assertIn('syscall', phases)
                self.assertIn('prepare', phases)
                self.assertIn('process', phases)
                self.assertEqual(result['disk']['3999500'][6:12], '414243')
                self.assertEqual(result['disk']['250000'][:4], '5a39')

    def test_cli_creates_three_kinds_of_output(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'results'
            completed = subprocess.run([sys.executable, str(ROOT / 'main.py'),
                                        str(ROOT / 'scenarios' / 'demo.json'),
                                        '--algorithm', 'all', '--output', str(output)],
                                       capture_output=True, text=True, check=True)
            for algorithm in ('FIFO', 'LOOK', 'NLOOK'):
                self.assertIn(algorithm + ':', completed.stdout)
                result = json.loads((output / f'{algorithm}.json').read_text(encoding='utf-8'))
                rows = [json.loads(line) for line in
                        (output / f'{algorithm}.jsonl').read_text(encoding='utf-8').splitlines()]
                self.assertEqual(rows[-1]['event'], 'end')
                self.assertEqual(rows[-1]['t_ns'], result['elapsed_ns'])
                self.assertEqual(result['operations'], 16)
                self.assertIn('dma_start', (output / f'{algorithm}.log').read_text(encoding='utf-8'))

    def test_bad_scenario_shape(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'scenario.json'
            for raw in ({'processes': {}}, {'processes': ['']},
                        {'processes': [[[]]]}, {'processes': [], 'system': []},
                        {'processes': [], 'initial_sectors': {'0': '', '00': ''}}):
                with self.subTest(raw=raw):
                    path.write_text(json.dumps(raw), encoding='utf-8')
                    with self.assertRaises(ValueError):
                        load_scenario(path)


if __name__ == '__main__':
    unittest.main()
