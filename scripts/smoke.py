"""Run against the actual patched VLMEvalKit tree without contacting a model."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageChops

from build import NAME, ROOT, pack


def smoke(kit, work):
    guard = work / 'sitecustomize.py'
    guard.write_text("""
import sys
def deny_network(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto', 'socket.gethostbyname'):
        raise RuntimeError('Offline audit blocked ' + event)
sys.addaudithook(deny_network)
""", encoding='utf8')
    import runpy
    runpy.run_path(str(guard))
    os.environ['PYTHONPATH'] = str(work) + os.pathsep + os.environ.get('PYTHONPATH', '')
    os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
    probe = "import socket; socket.getaddrinfo('offline.invalid', 443)"
    proc = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True)
    assert proc.returncode and 'Offline audit blocked socket.getaddrinfo' in proc.stderr
    print('Python socket audit enabled for main process and CLI, child DNS guard verified')
    os.environ.update(LMUData=str(work), HF_HUB_OFFLINE='1', PRED_FORMAT='xlsx')
    sys.path.insert(0, str(kit))
    import vlmeval
    from vlmeval.dataset import DATASET_MODALITY, DATASET_TYPE, MedDocProofread, build_dataset

    assert Path(vlmeval.__file__).resolve().is_relative_to(kit)
    assert DATASET_TYPE(NAME) == 'VQA' and DATASET_MODALITY(NAME) == 'IMAGE'
    dest = work / (NAME + '.tsv')
    pack(ROOT, dest)
    assert dest.read_bytes() == (ROOT / dest.name).read_bytes()
    print('TSV regeneration byte-identical')
    dataset = build_dataset(NAME)
    assert type(dataset) is MedDocProofread and len(dataset) == 160
    samples = [json.loads(s) for s in (ROOT / 'samples.jsonl').read_text(encoding='utf8').splitlines()]
    checked = set()
    for i, row in enumerate(samples):
        line = dataset.data.iloc[i]
        assert line['index'] == row['index'] and line['answer'] == row['answer']
        assert line['ocr'] == row['ocr'] and line['pair'] == row['pair']
        msg = dataset.build_prompt(i)
        assert msg == dataset.build_prompt(line)
        img, question = msg
        assert img['type'] == 'image' and question == dict(type='text', value=line['question'])
        assert question['value'].endswith(row['ocr'])
        if row['kind'] == 'positive':
            assert row['answer'] not in question['value']
        if row['image_path'] not in checked:
            with Image.open(img['value']) as actual, Image.open(ROOT / row['image_path']) as ref:
                assert actual.size == ref.size and not ImageChops.difference(actual, ref).getbbox()
            checked.add(row['image_path'])
    assert len(checked) == 15
    print('Registry, 160 prompts by position and Series, 15 pixel comparisons OK')
    frame = dataset.data.drop(columns='image').iloc[::-1].copy()
    path = work / 'oracle.xlsx'
    frame['prediction'] = frame['answer']
    frame['answer'] = 'do not trust predictions for references'
    frame.to_excel(path, index=False)
    assert dataset.evaluate(path)['Overall'] == 1
    frame['prediction'] = frame['ocr']
    path = work / 'copy.tsv'
    frame.to_csv(path, sep='\t', index=False)
    metrics = dataset.evaluate(path)
    assert metrics['Overall'] == 0 and metrics['ConservationRate'] == 1
    assert metrics['TrueErrorRecall'] == 0 and len(pd.read_csv(work / 'copy_results.csv')) == 160
    print('Shuffled XLSX oracle F1=1, TSV copy F1=0, conservation=1')
    for name in ['qwen2b', 'qwen8b', 'qwen2b-page', 'qwen8b-page']:
        results = json.loads((ROOT / f'evidence/{name}.json').read_text(encoding='utf8'))
        path = work / f'{name}.json'
        path.write_text(json.dumps(results['predictions']), encoding='utf8')
        assert dataset.evaluate(path) == results['metrics']
        print(f'{name} all raw predictions match via adapter')
    # Exercise the CLI against saved VLM predictions with reuse in eval-only mode.
    run = work / 'runs'
    model = 'Qwen3VL2B'
    prior = run / model / 'T20000101-000000'
    prior.mkdir(parents=True)
    evidence = json.loads((ROOT / 'evidence/qwen2b.json').read_text(encoding='utf8'))
    predictions = pd.DataFrame(evidence['predictions'])
    table = dataset.data.drop(columns='image').merge(predictions, on='index')
    table.to_excel(prior / f'{model}_{NAME}.xlsx', index=False)
    proc = subprocess.run([sys.executable, 'run.py', '--mode', 'eval', '--model', model,
                           '--data', NAME, '--work-dir', str(run)], cwd=kit,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    files = list(run.glob(f'{model}/T*/{model}_{NAME}_score.json'))
    if proc.returncode or len(files) != 1:
        raise RuntimeError(proc.stdout[-3500:])
    assert json.loads(files[0].read_text()) == evidence['metrics']
    print('run.py --mode eval, Qwen3VL2B XLSX, 160 rows match saved metrics')
    dest.write_bytes(b'corrupt')
    try:
        build_dataset(NAME)
    except ValueError as err:
        assert 'checksum' in str(err)
    else:
        raise AssertionError('Corrupt TSV accepted')
    print('Corrupt TSV rejected locally')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kit', type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without Python optimization')
    with tempfile.TemporaryDirectory() as tmp:
        smoke(args.kit.resolve(), Path(tmp))
