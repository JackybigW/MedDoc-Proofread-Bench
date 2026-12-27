"""Offline public baselines. All model files must already be local."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

from build import PROMPT, ROOT

sys.path.insert(0, str(ROOT / 'overlay/vlmeval/dataset'))
from meddoc_score import score  # noqa: E402

HASHES = {
    'fast': '7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2',
    'best': '8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba',
    'smol': '74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e',
}


def ocr_model(folder, name):
    import tesserocr as tess

    api = tess.PyTessBaseAPI(path=str(folder), lang=name, psm=tess.PSM.SINGLE_BLOCK,
                             oem=tess.OEM.LSTM_ONLY)

    def predict(image, box, ocr):
        rect = [round(v * image.size[i % 2] / 1000) for i, v in enumerate(box)]
        # Remove traces of surrounding lines at the edges of the PDF font box.
        x, y, u, v = rect
        api.SetImage(image.crop((x - 2, y + 4, u + 2, v - 6)))
        return ' '.join(api.GetUTF8Text().split()).replace('µ', 'μ')

    return predict


def vlm_model(folder):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(6)
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True, use_fast=False)
    processor.image_processor.size = {'longest_edge': 1024}
    model = AutoModelForImageTextToText.from_pretrained(
        folder, local_files_only=True, dtype=torch.float32).eval()

    @torch.inference_mode()
    def predict(image, box, ocr):
        content = [{'type': 'image'}, {'type': 'text', 'text': PROMPT.format(box=box, ocr=ocr)}]
        prompt = processor.apply_chat_template([{'role': 'user', 'content': content}],
                                               add_generation_prompt=True)
        inputs = processor(text=prompt, images=[image], return_tensors='pt')
        tokens = model.generate(**inputs, max_new_tokens=80, do_sample=False)
        return processor.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    return predict


def infer(name, folder, rows):
    predict = vlm_model(folder) if name == 'smol' else ocr_model(folder, name)
    predictions = []
    for r in rows:
        with Image.open(ROOT / r['image_path']) as img:
            output = predict(img, r['box'], r['ocr'])
        predictions.append(dict(index=r['index'], prediction=output))
        if len(predictions) % 10 == 0:
            print(len(predictions), flush=True)
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=HASHES)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    name = args.model
    weight = args.folder / ('model.safetensors' if name == 'smol' else name + '.traineddata')
    if hashlib.sha256(weight.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError('Check public model weights')
    rows = [json.loads(s) for s in (ROOT / 'samples.jsonl').read_text(encoding='utf8').splitlines()]
    if name == 'smol':
        # Pre-specified diagnostic subset, one full pair per fault category.
        pairs = set('pair01 pair02 pair03 pair06 pair07 pair10 pair29 pair34 pair36 pair44'.split())
        rows = [r for r in rows if r['pair'] in pairs]
    predictions = infer(name, args.folder, rows)
    metrics, _ = score(rows, predictions)
    print(metrics)
    args.out.write_text(json.dumps(dict(model=name, weights=HASHES[name], metrics=metrics,
                                        pairs=sorted({r["pair"] for r in rows}),
                                        predictions=predictions), indent=2, ensure_ascii=False) + '\n',
                        encoding='utf8')


if __name__ == '__main__':
    main()
