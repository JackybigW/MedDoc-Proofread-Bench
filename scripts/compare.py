"""Replay scores and separate over-corrections from diagnostic-only matches."""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from build import ROOT

sys.path.insert(0, str(ROOT / 'overlay/vlmeval/dataset'))
from meddoc_score import score  # noqa: E402


def edits(source, output):
    return [[i, source[i:j], output[k:l]] for tag, i, j, k, l in
            SequenceMatcher(a=source, b=output, autojunk=False).get_opcodes() if tag != 'equal']


def negative_reason(gold, output, compat_hit, truncated):
    if compat_hit:
        return 'format_only'
    if truncated:
        return 'truncated'
    if output.startswith(gold):
        return 'appended'
    # Only allow deleting the space and/or hyphen of a printed line break.
    if '- ' in gold and re.fullmatch('(?:- |-| |)'.join(map(re.escape, gold.split('- '))), output):
        return 'line_join'
    return 'other'


def compare(folder, dest):
    rows = [json.loads(line) for line in (ROOT / 'samples.jsonl').read_text(encoding='utf8').splitlines()]
    summary, misses = {}, []
    for name in ['qwen2b-page', 'qwen8b-page', 'qwen2b', 'qwen8b', 'fast', 'best', 'consensus']:
        data = json.loads((folder / (name + '.json')).read_text(encoding='utf8'))
        metrics, details = score(rows, data['predictions'])
        if metrics != data['metrics']:
            raise ValueError(f'Metrics mismatch for {name}')
        predictions = {r['index']: r['prediction'] for r in data['predictions']}
        truncated = {r['index'] for r in data['predictions'] if r.get('finish_reason') == 'length'}
        counts = Counter()
        for r, detail in zip(rows, details):
            if detail['hit']:
                continue
            if r['index'] in truncated:
                counts[r['kind'] + '_truncated'] += 1
            counts[r['kind'] + ('_format_only' if detail['compat_hit'] else '_noncompat')] += 1
            if not detail['positive'] and name.startswith('qwen'):
                output = predictions[r['index']]
                reason = negative_reason(r['answer'], output, detail['compat_hit'], r['index'] in truncated)
                counts['neg_' + reason] += 1
                misses.append(dict(run=name, index=r['index'], pair=r['pair'], page=r['image_path'], reason=reason,
                                   format_only=detail['compat_hit'], truncated=r['index'] in truncated,
                                   clean=r['answer'], prediction=output,
                                   edits=edits(r['answer'], output)))
        summary[name] = dict(**metrics, **{f'{side}_{kind}': counts[f'{side}_{kind}']
                                          for side in ('positive', 'negative')
                                          for kind in ('format_only', 'noncompat', 'truncated')})
        if name.startswith('qwen'):
            for reason in ('format_only', 'truncated', 'appended', 'line_join', 'other'):
                summary[name]['neg_' + reason] = counts['neg_' + reason]
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'comparison.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, ['run', *next(iter(summary.values()))], lineterminator='\n')
        writer.writeheader()
        for name, record in summary.items():
            writer.writerow(dict(run=name, **record))
    with (dest / 'overcorrections.jsonl').open('w', encoding='utf8') as f:
        for miss in misses:
            f.write(json.dumps(miss, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    compare(ROOT / 'evidence', args.out)
