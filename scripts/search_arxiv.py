"""Capture public arXiv Atom search results. Run separately from offline tests."""
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

QUERIES = [
    'all:"VLM Conservative OCR Proofreading"',
    'all:"Over-correction Benchmark"',
    'all:"OCR" AND all:"proofreading"',
    'all:"OCR" AND (all:"over-correction" OR all:"overcorrection")',
    'all:"OCR" AND (all:"post-correction" OR all:"postcorrection")',
    'all:"visual spelling correction"',
    'all:"OCR correction" AND (all:"benchmark" OR all:"multimodal")',
    'all:"OCR" AND all:"conservative" AND all:"correction"',
]


def search(query):
    url = 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode(
        dict(search_query=query, max_results=100))
    with urllib.request.urlopen(url, timeout=60) as response:
        root = ET.fromstring(response.read())
    entries = [{key: e.findtext('{*}' + key) for key in ('id', 'title')}
               for e in root.findall('{*}entry')]
    return dict(query=query, url=url, updated=root.findtext('{*}updated'),
                total=int(root.findtext('{*}totalResults')), entries=entries)


if __name__ == '__main__':
    results = []
    for query in QUERIES:
        if results:
            time.sleep(4)
        result = search(query)
        results.append(result)
        print(query, result['total'], flush=True, file=sys.stderr)
    print(json.dumps(results, ensure_ascii=False, indent=2))
