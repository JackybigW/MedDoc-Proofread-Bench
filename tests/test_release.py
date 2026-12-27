import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'overlay/vlmeval/dataset'))
from meddoc_score import score  # noqa: E402

sys.path.insert(0, str(ROOT / 'scripts'))
from build import PROMPT  # noqa: E402
from compare import negative_reason  # noqa: E402
from run_vlm import MODELS, TSV, inputs, payload  # noqa: E402

ROWS = [json.loads(line) for line in (ROOT / 'samples.jsonl').read_text(encoding='utf8').splitlines()]


class ReleaseTests(unittest.TestCase):
    def test_pairs(self):
        self.assertEqual(len(ROWS), 160)
        self.assertEqual(len({r['answer'] for r in ROWS}), 80)
        self.assertEqual(len({r['ocr'] for r in ROWS}), 160)
        groups = {}
        for row in ROWS:
            groups.setdefault(row['pair'], {})[row['kind']] = row
            self.assertIn(row['trap'], row['answer'])
        for pair in groups.values():
            a, b = pair['positive'], pair['negative']
            for k in ['answer', 'box', 'image_path', 'trap', 'boxes_px']:
                self.assertEqual(a[k], b[k])
            self.assertEqual(b['ocr'], b['answer'])
            self.assertNotEqual(a['ocr'], a['answer'])
            self.assertNotEqual(a['error'], 'none')
        self.assertEqual({r['error'] for r in ROWS}, {
            'none', 'confusable', 'unit', 'greek', 'subscript', 'column', 'decimal',
            'diacritic', 'spacing', 'linebreak', 'hyphen', 'superscript'})

    def test_provenance(self):
        with (ROOT / 'PROVENANCE.csv').open(encoding='utf8', newline='') as f:
            meta = list(csv.DictReader(f))
        self.assertEqual(len(meta), len(ROWS))
        self.assertEqual(len({m['pmcid'] for m in meta}), 12)
        for row, m in zip(ROWS, meta):
            for key in ['index', 'pair', 'kind']:
                self.assertEqual(str(row[key]), m[key])
            pmc = m['pmcid']
            self.assertRegex(pmc, r'^PMC[0-9]+$')
            self.assertEqual(m['pmc_url'], f'https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/')
            self.assertEqual(m['pdf_url'], f'https://pmc-oa-opendata.s3.amazonaws.com/{pmc}.1/{pmc}.1.pdf')
            self.assertEqual(m['license_url'], 'https://creativecommons.org/licenses/by/4.0/')
            self.assertEqual(m['license'], 'CC BY 4.0')
            self.assertTrue(m['authors'] and m['copyright'] and m['doi'])
            self.assertEqual(row['image_path'], m['image'])
            self.assertEqual(m['image'], f"pages/{pmc}_p{m['page']}.png")
            data = (ROOT / m['image']).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), m['png_sha256'])

    def test_regions(self):
        sizes = {}
        for path in (ROOT / 'pages').glob('*.png'):
            with Image.open(path) as im:
                self.assertGreaterEqual(im.width, 1700)
                sizes[str(path.relative_to(ROOT))] = im.size
                im.verify()
        self.assertEqual(len(sizes), 15)
        for r in ROWS:
            w, h = sizes[r['image_path']]
            for a, b, c, d in r['boxes_px']:
                self.assertTrue(0 < a < c < w and 0 < b < d < h)
                self.assertTrue(c < w / 2 or a > w / 2)
                x, y, u, v = r['box']
                self.assertTrue(x - 1 <= 1000 * a / w < 1000 * c / w <= u + 1)
                self.assertTrue(y - 1 <= 1000 * b / h < 1000 * d / h <= v + 1)

    def test_frozen_metadata(self):
        sources = json.loads((ROOT / 'evidence/sources.json').read_text())
        self.assertEqual(len(sources), 12)
        with (ROOT / 'PROVENANCE.csv').open(encoding='utf8') as f:
            rows = list(csv.DictReader(f))
        for source in sources:
            group = [r for r in rows if r['pmcid'] == source['pmcid']]
            self.assertEqual(len(group), source['rows'])
            self.assertTrue(source['open_access'])
            self.assertIs(source['retracted'], False)
            self.assertEqual(source['cc_by'], 'CC BY')
            for r in group:
                self.assertEqual(source['license_ref'], r['license_url'])
                self.assertEqual(source['metadata'], r['metadata_url'])
                for k in ('pdf_sha256', 'xml_sha256'):
                    self.assertEqual(source[k], r[k])

    def test_conventions(self):
        self.assertIn('inter- nal', PROMPT)
        self.assertIn('μ (U+03BC)', PROMPT)
        self.assertIn('µ (U+00B5)', PROMPT)
        self.assertTrue(any('sequen- tially' in r['answer'] for r in ROWS))
        for r in ROWS:
            gold = r['answer']
            self.assertTrue(gold.isprintable())
            self.assertNotIn('µ', gold)
            self.assertEqual(gold, ' '.join(gold.split()))
            if r['kind'] == 'positive':
                self.assertNotEqual(gold, r['ocr'].strip().replace('µ', 'μ'))

    def test_saved_predictions(self):
        for name in ['fast', 'best', 'consensus', 'qwen2b', 'qwen8b', 'qwen2b-page', 'qwen8b-page']:
            data = json.loads((ROOT / f'evidence/{name}.json').read_text(encoding='utf8'))
            metrics, details = score(ROWS, data['predictions'])
            self.assertEqual(metrics, data['metrics'])
            if name.startswith('qwen'):
                self.assertEqual(details, data['details'])
                self.assertEqual(data['weights'], MODELS[name[4:6]]['weights'])
                self.assertEqual(data['mode'], 'page' if name.endswith('-page') else 'zoom')
                self.assertEqual(data['tsv_sha256'], hashlib.sha256(TSV.read_bytes()).hexdigest())

    def test_checkpoint_coverage(self):
        for size, count in [('2b', 168), ('8b', 28)]:
            checkpoints = []
            for suffix in ('-page', ''):
                path = ROOT / f'evidence/qwen{size}{suffix}.json'
                run = json.loads(path.read_text(encoding='utf8'))
                indices = run['resumed']['indices']
                checkpoints.append(indices)
                own = indices[run['mode']]
                self.assertEqual(len(set(own)), len(own))
                self.assertTrue(set(own) <= {r['index'] for r in run['predictions']})
            self.assertEqual(*checkpoints)
            self.assertEqual(sum(map(len, checkpoints[0].values())), count)

    def test_overcorrection_log(self):
        self.assertEqual(negative_reason('inter- nal', 'internal', False, False), 'line_join')
        self.assertEqual(negative_reason('0.2 mg', '0.25 mg', False, False), 'other')
        self.assertEqual(negative_reason('Hb', 'HbA1c', False, False), 'appended')
        self.assertEqual(negative_reason('Hb', 'HbA1c', False, True), 'truncated')
        records = (ROOT / 'evidence/overcorrections.jsonl').read_text(encoding='utf8')
        misses = [json.loads(s) for s in records.splitlines()]
        for model in ['qwen2b', 'qwen8b', 'qwen2b-page', 'qwen8b-page']:
            data = json.loads((ROOT / f'evidence/{model}.json').read_text(encoding='utf8'))
            group = [r for r in misses if r['run'] == model]
            self.assertEqual(len(group), 80 - data['metrics']['Preserved'])
            expected = {r['index'] for r in data['details'] if not r['positive'] and not r['hit']}
            self.assertEqual({r['index'] for r in group}, expected)
            for miss in group:
                self.assertEqual(ROWS[miss['index'] - 1]['answer'], miss['clean'])
                self.assertNotEqual(miss['clean'], miss['prediction'])

    def test_requests(self):
        hashes = {}
        for index, page, question in inputs(TSV):
            r = ROWS[index - 1]
            self.assertEqual(question, PROMPT.format(**r))
            self.assertEqual(page, (ROOT / r['image_path']).read_bytes())
            for mode in ['zoom', 'page']:
                req = payload(page, question, mode)
                self.assertEqual(len(req['messages']), 1)
                parts = req['messages'][0]['content']
                self.assertEqual([p['type'] for p in parts], ['image_url'] * (1 + (mode == 'zoom')) + ['text'])
                self.assertTrue(parts[-1]['text'].endswith(question))
                hashes[mode, index] = hashlib.sha256(json.dumps(req).encode()).hexdigest()
        self.assertEqual(len(hashes), 320)
        for name in ['qwen2b', 'qwen8b', 'qwen2b-page', 'qwen8b-page']:
            data = json.loads((ROOT / f'evidence/{name}.json').read_text(encoding='utf8'))
            for p in data['predictions']:
                self.assertEqual(p['request_sha256'], hashes[data['mode'], p['index']])
                self.assertGreater(p['prompt_tokens'], 0)
                self.assertGreater(p['completion_tokens'], 0)


if __name__ == '__main__':
    unittest.main()
