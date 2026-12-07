import argparse
import json
from pathlib import Path

from simulator.disk import DiskGeometry
from simulator.kernel import Kernel
from simulator.model import Operation, SystemConfig


def load_scenario(path: Path):
    raw = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or set(raw) - {'disk', 'system', 'initial_sectors', 'processes'}:
        raise ValueError('Invalid scenario fields')
    for name in ('disk', 'system', 'initial_sectors'):
        if not isinstance(raw.get(name, {}), dict):
            raise ValueError(f'{name} must be an object')
    geometry = DiskGeometry(**raw.get('disk', {}))
    config = SystemConfig(geometry=geometry, **raw.get('system', {}))
    initial = {}
    for address, data in raw.get('initial_sectors', {}).items():
        sector = int(address)
        if sector in initial:
            raise ValueError('Duplicate initial sector')
        initial[sector] = bytes.fromhex(data)
    if not isinstance(raw.get('processes'), list):
        raise ValueError('processes must be an array')
    programs = []
    for program in raw['processes']:
        if not isinstance(program, list):
            raise ValueError('A process must be an array of operations')
        operations = []
        for entry in program:
            if not isinstance(entry, dict):
                raise ValueError('An operation must be an object')
            fields = dict(entry)
            if 'data' in fields:
                fields['data'] = bytes.fromhex(fields['data'])
            operations.append(Operation(**fields))
        programs.append(operations)
    return config, programs, initial


def trace_line(event: dict) -> str:
    details = ' '.join(f'{key}={json.dumps(value, ensure_ascii=False, separators=(",", ":"))}'
                       for key, value in event.items() if key not in ('t_ns', 'event'))
    whole, fraction = divmod(event['t_ns'], 1_000_000)
    return f'{whole}.{fraction:06d} ms | {event["event"]:<14} | {details}'


def main() -> None:
    parser = argparse.ArgumentParser(description='HDD scheduling and LFU cache simulation')
    parser.add_argument('scenario', type=Path)
    parser.add_argument('--algorithm', choices=('FIFO', 'LOOK', 'NLOOK', 'all'), default='all')
    parser.add_argument('--output', type=Path, help='Directory for logs and summaries')
    parser.add_argument('--trace', action='store_true', help='Print all events')
    args = parser.parse_args()
    try:
        config, programs, initial = load_scenario(args.scenario)
        algorithms = ('FIFO', 'LOOK', 'NLOOK') if args.algorithm == 'all' else (args.algorithm,)
        for algorithm in algorithms:
            kernel = Kernel(config, programs, algorithm, initial)
            result = kernel.run()
            if args.trace:
                print(f'\n{algorithm}')
                for event in kernel.events:
                    print(trace_line(event))
            print(f'{algorithm}: elapsed={result["elapsed_ns"] / 1_000_000:.6f} ms, '
                  f'seek={result["seek_ns"] / 1_000_000:.6f} ms, '
                  f'reads={result["disk_reads"]}, writes={result["disk_writes"]}, '
                  f'hits={result["cache_hits"]}, misses={result["cache_misses"]}, '
                  f'pending={result["cache_pending"]}')
            if args.output:
                args.output.mkdir(parents=True, exist_ok=True)
                (args.output / f'{algorithm}.log').write_text(
                    '\n'.join(map(trace_line, kernel.events)) + '\n', encoding='utf-8')
                (args.output / f'{algorithm}.jsonl').write_text(
                    ''.join(json.dumps(event, ensure_ascii=False) + '\n' for event in kernel.events),
                    encoding='utf-8')
                (args.output / f'{algorithm}.json').write_text(
                    json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
