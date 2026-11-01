"""Offline parsing audit of saved errors; never executes tools or requests a model."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gtta.decoding import settings
from gtta.decoding.flexible import decode
from gtta.upstream import docs_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs', type=Path, default=Path('outputs'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = []
    options = settings({'mode': 'flexible'})
    for run in sorted(args.outputs.iterdir()):
        if not run.is_dir():
            continue
        for folder in ('exploration', 'evaluation'):
            for path in sorted((run / folder).rglob('*.json')):
                data = json.loads(path.read_text())
                trajectory = data.get('value', data) if isinstance(data, dict) else {}
                if 'turns' not in trajectory:
                    continue
                documents = docs_for(trajectory['classes'])
                for turn_idx, turn in enumerate(trajectory['turns']):
                    for step in turn['steps']:
                        if 'decode_error' not in step:
                            continue
                        result = decode(step['assistant'], documents, options)
                        records.append({'file': str(path), 'turn': turn_idx, 'step': step['step'],
                                        'original_error': step['decode_error'],
                                        'status': result.status, 'error': result.error,
                                        'detail': result.detail,
                                        'transformations': result.transformations,
                                        'calls': result.execution_calls()})
    report = {'scope': 'Saved error steps, including copied histories; parsing only, no task scores',
              'counts': dict(Counter(r['status'] for r in records)), 'records': records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report['counts'], ensure_ascii=False))


if __name__ == '__main__':
    main()
