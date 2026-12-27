"""Evaluate a complete CSV, TSV, JSON array or JSONL file with index and prediction."""
import argparse
import csv
import json
import sys
from pathlib import Path

from build import ROOT

sys.path.insert(0, str(ROOT / 'overlay/vlmeval/dataset'))
from meddoc_score import score  # noqa: E402


def load_predictions(path):
    with path.open(encoding='utf8', newline='') as f:
        if path.suffix == '.jsonl':
            return [json.loads(line) for line in f]
        if path.suffix == '.json':
            value = json.load(f)
            return value['predictions'] if isinstance(value, dict) else value
        if path.suffix in {'.tsv', '.csv'}:
            return list(csv.DictReader(f, delimiter='\t' if path.suffix == '.tsv' else ','))
        raise ValueError('Expected .json, .jsonl, .tsv or .csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('--details', type=Path)
    args = parser.parse_args()
    refs = [json.loads(s) for s in (ROOT / 'samples.jsonl').read_text(encoding='utf8').splitlines()]
    metrics, details = score(refs, load_predictions(args.input))
    if args.details:
        args.details.write_text(''.join(json.dumps(row) + '\n' for row in details), encoding='utf8')
    print(json.dumps(metrics, indent=2))
