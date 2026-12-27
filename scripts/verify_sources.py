"""Audit the frozen releases against an independent, local cache of PMC objects."""
import csv
import hashlib
import json
import sys
from pathlib import Path

from build import ROOT, source


def audit(cache):
    with (ROOT / 'PROVENANCE.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    results = []
    for pmcid in sorted({r['pmcid'] for r in rows}):
        for ext in ('pdf', 'xml', 'json'):
            if not (cache / f'{pmcid}.{ext}').is_file():
                raise FileNotFoundError(f'Missing PMC object {pmcid}.{ext}')
        doc, fields = source(cache, pmcid)
        group = [r for r in rows if r['pmcid'] == pmcid]
        if any(any(row[k] != str(v) for k, v in fields.items()) for row in group):
            raise ValueError(f'Provenance mismatch for {pmcid}')
        pages = sorted(set(int(r['page']) for r in group))
        for r in {r['page']: r for r in group}.values():
            page = doc[int(r['page']) - 1]
            png = page.get_pixmap(dpi=216, alpha=False, annots=False).tobytes('png')
            if hashlib.sha256(png).hexdigest() != r['png_sha256']:
                raise ValueError(f"Unexpected render for {r['image']}")
        metadata = json.loads((cache / (pmcid + '.json')).read_bytes())
        results.append(dict(
            pmcid=pmcid, pages=pages, rows=len(group), metadata=fields['metadata_url'],
            cc_by=metadata['license_code'], license_ref=fields['license_url'],
            open_access=metadata['is_pmc_openaccess'], retracted=metadata['is_retracted'],
            pdf_sha256=fields['pdf_sha256'], xml_sha256=fields['xml_sha256']))
    return results


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
