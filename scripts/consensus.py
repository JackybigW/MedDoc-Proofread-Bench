"""Apply a conservative agreement rule to two saved, independent OCR outputs."""
import argparse
import json
import sys
from pathlib import Path

from build import ROOT

sys.path.insert(0, str(ROOT / 'overlay/vlmeval/dataset'))
from meddoc_score import score  # noqa: E402


def agree(ocr, first, second):
    return first if first == second and first else ocr


def combine():
    rows = [json.loads(s) for s in (ROOT / 'samples.jsonl').read_text(encoding='utf8').splitlines()]
    by_model = []
    for name in ('fast', 'best'):
        data = json.loads((ROOT / f'evidence/{name}.json').read_text(encoding='utf8'))
        by_model.append({r['index']: r['prediction'] for r in data['predictions']})
    predictions = [dict(index=r['index'], prediction=agree(
        r['ocr'], by_model[0][r['index']], by_model[1][r['index']])) for r in rows]
    metrics, _ = score(rows, predictions)
    return dict(model='consensus', metrics=metrics, predictions=predictions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    result = combine()
    print(result['metrics'])
    parser.parse_args().out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n',
                                       encoding='utf8')
