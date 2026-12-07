import argparse
import csv
import json
import random
from pathlib import Path

from main import load_scenario, trace_line
from simulator.kernel import Kernel


ALGORITHMS = ('FIFO', 'LOOK', 'NLOOK')
ROOT = Path(__file__).resolve().parent


def reading(sector):
    return {'kind': 'read', 'sector': sector, 'offset': 2, 'length': 4}


def writing(sector, value):
    return {'kind': 'write', 'sector': sector, 'offset': 3, 'length': 2,
            'data': value.to_bytes(2, 'big').hex()}


def workload(pattern, count=6, size=120):
    rng = random.Random(3612)
    if pattern == 'nearby':
        addresses = [1_800_000 + 7 * i for i in range(size)]
    elif pattern == 'scattered':
        addresses = rng.sample(range(5_000_000), size)
    elif pattern == 'mixed':
        shared = [750_012, 1_825_009, 3_100_020, 4_650_031, 2_450_002]
        addresses = [shared[(i // 3 + i % 3) % len(shared)] if i % 3 != 2
                     else 400_000 + i * 31_003 for i in range(size)]
    else:
        raise ValueError('Unknown workload')
    operations = [writing(address, i + 1) if pattern == 'mixed' and i % 7 == 0
                  else reading(address) for i, address in enumerate(addresses)]

    return {'system': {'initial_head': 3600},
            'processes': [operations[i::count] for i in range(count)]}


def cache_workload():
    hot = [2_000 + 500 * i for i in range(6)]
    addresses = []
    for cycle in range(8):
        scan = [2_000_000 + cycle * 10_000 + i * 500 for i in range(5)]
        addresses.extend(hot + scan + hot)
    return {'processes': [[reading(address) for address in addresses]]}


def cases():
    for pattern in ('nearby', 'scattered', 'mixed'):
        yield 'workload', pattern, workload(pattern), ALGORITHMS
    for left, middle in ((1, 1), (2, 3), (4, 4), (6, 2)):
        scenario = cache_workload()
        scenario['system'] = {'left_limit': left, 'middle_limit': middle}
        yield 'cache', f'L{left}_M{middle}', scenario, ('FIFO',)
    for batch in (1, 2, 4, 8, 16):
        scenario = workload('scattered', count=10)
        scenario['system']['batch_size'] = batch
        yield 'batch', f'N{batch}', scenario, ('NLOOK',)
    for count in (1, 4, 8, 12):
        yield 'processes', f'P{count}', workload('scattered', count=count), ALGORITHMS
    demo = json.loads((ROOT / 'scenarios' / 'demo.json').read_text(encoding='utf-8'))
    yield 'timing', 'standard', demo, ALGORITHMS
    slow = json.loads(json.dumps(demo))
    slow['disk'] = {'rpm': 750}
    slow['system'].update(read_ns=30_000_000, write_ns=45_000_000,
                          prepare_ns=55_000_000, process_ns=60_000_000)
    yield 'timing', 'slow', slow, ALGORITHMS


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def measure(group, name, config, programs, initial, algorithm, output):
    kernel = Kernel(config, programs, algorithm, initial)
    result = kernel.run()
    events = kernel.events
    irq_phases = {phase: sum(e['event'] == 'irq_start' and e['phase'] == phase for e in events)
                  for phase in ('prepare', 'process', 'syscall')}
    operations = result['operations']
    row = {'group': group, 'case': name, 'algorithm': algorithm,
           'processes': len(programs), 'buffers': config.buffers,
           'left_limit': config.left_limit, 'middle_limit': config.middle_limit,
           'batch_size': config.batch_size, 'rpm': config.geometry.rpm}
    row.update({key: result[key] for key in (
        'operations', 'elapsed_ns', 'seek_ns', 'dma_ns', 'user_ns', 'syscall_ns', 'irq_ns',
        'idle_ns', 'disk_reads', 'disk_writes', 'cache_hits', 'cache_misses',
        'cache_pending', 'buffer_waits', 'dispatches', 'syscall_latency_ns')})
    row.update(hit_percent=f'{100 * result["cache_hits"] / operations:.6f}',
               mean_syscall_ms=f'{result["syscall_latency_ns"] / operations / 1_000_000:.6f}',
               cpu_busy_percent=f'{100 * (result["elapsed_ns"] - result["idle_ns"]) / result["elapsed_ns"]:.6f}',
               irq_prepare=irq_phases['prepare'], irq_process=irq_phases['process'],
               irq_syscall=irq_phases['syscall'])
    if group == 'timing':
        folder = output / 'traces' / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'{algorithm}.log').write_text('\n'.join(map(trace_line, events)) + '\n', encoding='utf-8')
        write_json(folder / f'{algorithm}.json', result)
    return row


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    inputs = output / 'inputs'
    inputs.mkdir(exist_ok=True)
    rows = []
    for group, name, scenario, algorithms in cases():
        path = inputs / f'{group}_{name}.json'
        write_json(path, scenario)
        config, programs, initial = load_scenario(path)
        for algorithm in algorithms:
            rows.append(measure(group, name, config, programs, initial, algorithm, output))
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Completed {len(rows)} simulations, {sum(r["operations"] for r in rows)} operations.')
    print(f'Results: {output / "summary.csv"}')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HDD and LFU experiments')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    run(parser.parse_args().output)
