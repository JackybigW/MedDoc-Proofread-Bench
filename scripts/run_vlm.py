"""Offline Qwen3-VL evaluation with a private, temporary llama.cpp process."""
import argparse
import base64
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import hashlib
import http.client
import io
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

from build import NAME, ROOT, digest

sys.path.insert(0, str(ROOT / 'overlay/vlmeval/dataset'))
from meddoc_score import score  # noqa: E402

MODELS = {
    '2b': {
        'repo': 'ggml-org/Qwen3-VL-2B-Instruct-GGUF',
        'revision': 'ea6a11058182570be6436b9a2e4ee7f7b49f908d',
        'weights': {
            'Qwen3-VL-2B-Instruct-Q8_0.gguf': 'b7802e29f71a9e5b5e3f83f613df898a2204342dcea71a231ea501d481813c39',
            'mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf': '69066c8f279ec85ff48ab4059f6ebba0d2932ca57667f2bbdac7d9805bca9e7b',
        },
    },
    '8b': {
        'repo': 'unsloth/Qwen3-VL-8B-Instruct-GGUF',
        'revision': 'b93a7ee713758252c555be4210c00540df954dc2',
        'weights': {
            'Qwen3-VL-8B-Instruct-Q4_K_M.gguf': '108e7ff92b78eefd3db4741885104acba514255c11b617d3c7b197a5f46efe89',
            'mmproj-F16.gguf': 'd406d03ebabefdef86a2c86bf0c1b65f9e046f7a81c218f25de4931b46a07fc4',
        },
    },
}
ZOOM = 'Image 1 is the full page. Image 2 is a magnified view of the target box.\n'
TSV = ROOT / (NAME + '.tsv')
HOST = '127.0.0.1'


def inputs(path):
    """Resolve TSV image references. Never expose scoring fields to inference."""
    csv.field_size_limit(32 * 1024 * 1024)
    pages, items = {}, []
    with path.open(encoding='utf8', newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            image = row['image']
            if image.isdigit():
                page = image
            else:
                page = row['index']
                pages[page] = base64.b64decode(image, validate=True)
            items.append((page, int(row['index']), row['question']))
    # Reuse only identical prompt prefixes. Each request has a single user message.
    for page, index, question in sorted(items):
        yield index, pages[page], question


def zoom(page, question):
    box = json.loads(re.search(r'in box (\[\d+, \d+, \d+, \d+\])', question)[1])
    with Image.open(io.BytesIO(page)) as image:
        x, y, u, v = [round(n * image.size[k % 2] / 1000) for k, n in enumerate(box)]
        # Trim traces of the neighboring line at the font-box edges.
        region = image.crop((x - 2, y + 4, u + 2, v - 6))
        region = region.resize((region.width * 2, region.height * 2), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        ImageOps.expand(region, border=16, fill='white').save(out, format='PNG')
        return out.getvalue()


def payload(page, question, mode):
    images = [page]
    if mode == 'zoom':
        images.append(zoom(page, question))
        question = ZOOM + question
    parts = [dict(type='image_url', image_url=dict(url='data:image/png;base64,' +
                                                   base64.b64encode(img).decode('ascii'))) for img in images]
    parts.append(dict(type='text', text=question))
    return dict(messages=[dict(role='user', content=parts)], temperature=0, seed=42,
                max_tokens=128, cache_prompt=True, stream=False)


def local_request(port, data=None):
    conn = http.client.HTTPConnection(HOST, port, timeout=1800)
    try:
        if data is None:
            conn.request('GET', '/health')
        else:
            conn.request('POST', '/v1/chat/completions', data, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        raw = response.read()
        if response.status == 503 and data is None:
            return None
        if response.status != 200:
            raise RuntimeError((response.status, raw[:200]))
        return json.loads(raw)
    finally:
        conn.close()


def check_files(args, config):
    files = []
    for filename, expected in config['weights'].items():
        path = args.weights / filename
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                raise ValueError(f'Check weights for {filename}')
        files.append(path)
    return files


def server(args, config, files, cpus):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    prefix = ['taskset', '-c', cpus] if cpus else []
    proc = subprocess.Popen([*prefix, args.server, '--host', HOST, '--port', str(port), '--offline',
                             '--no-webui', '-m', files[0], '--mmproj', files[1], *config['options']])
    return proc, port


def run(args, config, files, cpus, jobs):
    proc, port = server(args, config, files, cpus)
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise RuntimeError('Server exited before loading')
            try:
                if local_request(port):
                    break
            except ConnectionRefusedError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError('Waiting for local model')
        rows = []
        for mode, index, page, question in jobs:
            request = json.dumps(payload(page, question, mode)).encode()
            response = local_request(port, request)
            choice = response['choices'][0]
            usage = response['usage']
            row = dict(index=index, prediction=choice['message']['content'],
                       finish_reason=choice['finish_reason'], prompt_tokens=usage['prompt_tokens'],
                       completion_tokens=usage['completion_tokens'], request_sha256=digest(request))
            rows.append((mode, row))
            print(json.dumps(dict(mode=mode, **row), ensure_ascii=False), flush=True)
        return rows
    finally:
        proc.terminate()
        proc.wait(timeout=60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('size', choices=MODELS)
    parser.add_argument('server', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--mode', choices=['page', 'zoom', 'both'], default='both')
    parser.add_argument('--cpu-groups', nargs='+', help='Optional Linux taskset list per worker')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--batch-threads', type=int, default=5)
    parser.add_argument('--resume', type=Path, help='Trusted checkpoint from this model and dataset')
    args = parser.parse_args()
    version = subprocess.check_output([args.server, '--version'], stderr=subprocess.STDOUT, text=True)
    groups = args.cpu_groups or [None]
    modes = ['page', 'zoom'] if args.mode == 'both' else [args.mode]
    config = dict(**MODELS[args.size], runtime=version.strip().splitlines()[0],
                  tsv_sha256=digest(TSV.read_bytes()), workers=len(groups),
                  options=['-ngl', '0', '-t', str(args.threads), '-tb', str(args.batch_threads), '-np', '1',
                           '-c', '4096', '-b', '2048', '-ub', '2048', '--image-max-tokens', '1536',
                           '--threads-http', '2', '--poll', '0', '--poll-batch', '0', '--no-warmup'])
    files = check_files(args, config)
    batches = [[] for _ in groups]
    # Group by exact page, then by visible box in zoom mode for prefix reuse.
    # Each call still starts from a single message. Do not inspect labels or predictions.
    pages = [list(g) for _, g in groupby(inputs(TSV), key=lambda x: x[1])]
    for page_rows in sorted(pages, key=len, reverse=True):
        batch = min(batches, key=len)
        for mode in modes:
            if mode == 'zoom':
                page_rows = sorted(page_rows, key=lambda r: r[2].split(']', 1)[0])
            batch.extend((mode, *row) for row in page_rows)
    rows = []
    if args.resume:
        checkpoint = json.loads(args.resume.read_text(encoding='utf8'))
        for key in ('weights', 'revision', 'tsv_sha256', 'runtime'):
            if config[key] != checkpoint[key]:
                raise ValueError(f'Wrong checkpoint {key}')
        completed = {}
        for item in checkpoint['rows']:
            key = (item.pop('mode'), item['index'])
            if key in completed:
                raise ValueError('Duplicate checkpoint record')
            completed[key] = item
        config['resumed'] = dict(options=checkpoint['options'], indices={
            m: sorted(i for mode, i in completed if mode == m) for m in modes})
        for batch in batches:
            remaining = []
            for mode, index, page, question in batch:
                row = completed.pop((mode, index), None)
                if row is None:
                    remaining.append((mode, index, page, question))
                    continue
                if row['request_sha256'] != digest(json.dumps(payload(page, question, mode)).encode()):
                    raise ValueError('Changed checkpoint request')
                rows.append((mode, row))
            batch[:] = remaining
        if completed:
            raise ValueError('Unexpected checkpoint indices')
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        futures = [pool.submit(run, args, config, files, cpus, batch)
                   for cpus, batch in zip(groups, batches) if batch]
        rows.extend(item for f in futures for item in f.result())
    for mode in modes:
        predictions = sorted((r for m, r in rows if m == mode), key=lambda r: r['index'])
        path = args.out
        if mode == 'page' and args.mode == 'both':
            path = path.with_stem(path.stem + '-page')
        save(path, dict(**config, mode=mode), predictions)


def save(path, config, predictions):
    refs = [json.loads(s) for s in (ROOT / 'samples.jsonl').read_text(encoding='utf8').splitlines()]
    metrics, details = score(refs, predictions)
    result = dict(**config, predictions=predictions, metrics=metrics, details=details)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    print(metrics)


if __name__ == '__main__':
    main()
