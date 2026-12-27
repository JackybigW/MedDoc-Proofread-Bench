"""Rebuild the test set from versioned PMC OA objects, or repack it offline."""
import argparse
import base64
import csv
import hashlib
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = 'MedDoc-Proofread-Bench'
LICENSE = 'https://creativecommons.org/licenses/by/4.0/'
PROMPT = (
    'Proofread the OCR fragment against the printed text in box {box} '
    '(left, top, right, bottom on the full page, 0–1000 from top left). '
    'Read only this column or table cell. Copy the candidate exactly if faithful. '
    'Preserve original spelling, typos, case, numbers and punctuation. '
    'Join consecutive printed lines with exactly one ASCII space. Keep any visible '
    'line-end hyphen before that space (inter- then nal becomes inter- nal). '
    'Use single spaces between words and no outer whitespace. Write subscript and '
    'superscript characters on the baseline (CO₂ becomes CO2). Separate a leading '
    'footnote marker with one space, attach a trailing one. Put spaces around '
    '= ± × < > and use − for a minus sign. For micro always use '
    'Greek μ (U+03BC), never µ (U+00B5) or u. Output only the fragment.\n'
    'OCR fragment: {ocr}')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source(cache, pmcid):
    import pymupdf as pdf

    base = f'https://pmc-oa-opendata.s3.amazonaws.com/{pmcid}.1/{pmcid}.1.'

    def fetch(ext):
        path = cache / f'{pmcid}.{ext}'
        if not path.exists():
            with urllib.request.urlopen(base + ext, timeout=90) as response:
                path.write_bytes(response.read())
        data = path.read_bytes()
        if ext != 'json':
            expected = meta[ext + '_url'].split('?md5=')[-1]
            if hashlib.md5(data).hexdigest() != expected:
                raise ValueError(f'Mismatched PMC {ext} checksum for {pmcid}')
        return data

    meta = json.loads(fetch('json'))
    if not (meta['pmcid'] == pmcid and meta['version'] == 1 and meta['is_pmc_openaccess']
            and meta['is_retracted'] is False and meta['license_code'] == 'CC BY'):
        raise ValueError(f'Ineligible PMC record {pmcid}')
    xml = fetch('xml')
    article = ET.fromstring(xml).find('./front/article-meta')
    if article.findtext('permissions/license/{*}license_ref') != LICENSE:
        raise ValueError(f'Unexpected license for {pmcid}')
    authors = [' '.join(n.findtext(k, '') for k in ('given-names', 'surname')).strip()
               for n in article.findall('contrib-group/contrib[@contrib-type="author"]/name')]
    if not authors:
        raise ValueError('Missing attribution')
    data = fetch('pdf')
    fields = dict(pmcid=pmcid, pmc_url=f'https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/',
                  pdf_url=base + 'pdf', license='CC BY 4.0', license_url=LICENSE,
                  metadata_url=base + 'json', xml_url=base + 'xml', doi=meta['doi'],
                  title=meta['title'], authors='; '.join(authors), citation=meta['citation'],
                  copyright=article.findtext('permissions/copyright-statement'),
                  pdf_sha256=digest(data), xml_sha256=digest(xml))
    return pdf.open(stream=data, filetype='pdf'), fields


def render(page, dest):
    if page.get_images() or page.rotation:
        raise ValueError('Review page for non-text content or rotation')
    pix = page.get_pixmap(dpi=216, alpha=False, annots=False)
    dest.write_bytes(pix.tobytes('png'))
    lines = []
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            text = ''.join(s['text'] for s in line['spans'])
            text = text.replace('\u00ad', '').replace('µ', 'μ')
            lines.append((' '.join(text.split()), line['bbox']))
    return lines, digest(dest.read_bytes()), [pix.width, pix.height]


def generate(cache, out):
    cache.mkdir(exist_ok=True, parents=True)
    (out / 'pages').mkdir(exist_ok=True, parents=True)
    docs, pages, rows, provenance = {}, {}, [], []
    with (ROOT / 'selections.psv').open(encoding='utf8') as f:
        specs = list(csv.reader(f, delimiter='|'))[1:]
    for n, (src, loc, printed, noise, error, trap) in enumerate(specs, 1):
        number, pg = src.split('.')
        pmcid, pg = 'PMC' + number, int(pg)
        if pmcid not in docs:
            docs[pmcid] = source(cache, pmcid)
        doc, metadata = docs[pmcid]
        page = doc[pg - 1]
        path = f'pages/{pmcid}_p{pg}.png'
        if src not in pages:
            pages[src] = render(page, out / path)
        lines, sha, size = pages[src]
        ends = list(map(int, loc.split('-')))
        target = lines[ends[0]:ends[-1] + 1]
        gold = ' '.join(t for t, _ in target)
        if gold.count(printed) != 1 or trap not in gold:
            raise ValueError((n, printed, trap, gold))
        if error == 'column':
            adjacent, bounds = lines[int(noise[1:])]
            if abs(bounds[0] - target[-1][1][0]) < 200 or abs(bounds[1] - target[-1][1][1]) > 3:
                raise ValueError('Wrong adjacent column')
            noise = printed.split()[0] + ' ' + adjacent.split()[0]
        boxes = [[round(v * 3) for v in b] for _, b in target]
        rect = [fn(b[k] for b in boxes) for k, fn in enumerate([min, min, max, max])]
        norm = [round(1000 * v / size[k % 2]) for k, v in enumerate(rect)]
        for kind in ('positive', 'negative'):
            ocr = gold.replace(printed, noise) if kind == 'positive' else gold
            if (ocr != gold) != (kind == 'positive'):
                raise ValueError('Invalid pair')
            rows.append(dict(pair=f'pair{n:02}', kind=kind, image_path=path, boxes_px=boxes,
                             box=norm, ocr=ocr, answer=gold, trap=trap,
                             error=error if kind == 'positive' else 'none'))
            provenance.append(dict(**metadata, page=pg, image=path, png_sha256=sha,
                                   lines=loc, change='Rendered page, transcribed lines'
                                   + (f', injected {error}' if kind == 'positive' else '')))
    # Stable shuffle. An odd/even index should not reveal the class.
    order = sorted(range(len(rows)), key=lambda i: digest(f'meddoc-{i}'.encode()))
    with (out / 'samples.jsonl').open('w', encoding='utf8') as f, (
            out / 'PROVENANCE.csv').open('w', encoding='utf8', newline='') as g:
        writer = csv.DictWriter(g, ['index', 'pair', 'kind', *provenance[0]], lineterminator='\n')
        writer.writeheader()
        for idx, i in enumerate(order, 1):
            row = rows[i]
            f.write(json.dumps(dict(index=idx, **row), ensure_ascii=False) + '\n')
            writer.writerow(dict(index=idx, pair=row['pair'], kind=row['kind'], **provenance[i]))


def pack(root, dest):
    seen = {}
    with (root / 'samples.jsonl').open(encoding='utf8') as src, dest.open(
            'w', encoding='utf8', newline='') as out:
        writer = csv.writer(out, delimiter='\t', lineterminator='\n')
        writer.writerow(['index', 'image', 'question', 'answer', 'ocr', 'pair'])
        for line in src:
            row = json.loads(line)
            img = row['image_path']
            if img not in seen:
                value = base64.b64encode((root / img).read_bytes()).decode('ascii')
                seen[img] = row['index']
            else:
                value = seen[img]
            writer.writerow([row['index'], value, PROMPT.format(**row), row['answer'],
                             row['ocr'], row['pair']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, help='Enable PDF rebuild using this external cache')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cache:
        generate(args.cache, args.out)
    pack(args.out if args.cache else ROOT, args.out / (NAME + '.tsv'))
