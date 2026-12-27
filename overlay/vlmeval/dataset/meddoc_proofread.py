"""MedDoc-Proofread-Bench, a paired document fidelity test."""
from pathlib import Path

import pandas as pd

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load, md5
from .image_base import ImageBaseDataset
from .meddoc_score import score


class MedDocProofread(ImageBaseDataset):
    TYPE = 'VQA'
    force_use_dataset_prompt = True
    # Local staging only. Set the final download URL after release approval.
    DATASET_URL = {'MedDoc-Proofread-Bench': ''}
    DATASET_MD5 = {'MedDoc-Proofread-Bench': '51307185105ad72033948a433e94766f'}
    PASS_K_HIT_COL = 'hit'
    PASS_K_DETAIL_FORMAT = 'csv'

    def __init__(self, dataset='MedDoc-Proofread-Bench', **kwargs):
        super().__init__(dataset=dataset, **kwargs)

    def load_data(self, dataset):
        if not self.DATASET_URL[dataset]:
            path = Path(LMUDataRoot()) / f'{dataset}.tsv'
            if not path.is_file():
                raise FileNotFoundError(f'Place the reviewed dataset at {path}')
            if md5(str(path)) != self.DATASET_MD5[dataset]:
                raise ValueError('MedDoc TSV checksum mismatch')
        return super().load_data(dataset)

    def build_prompt(self, line):
        # The full instruction lives in question, also for models with custom prompts.
        return super().build_prompt(line)

    def evaluate(self, eval_file, **judge_kwargs):
        eval_file = str(eval_file)
        data = pd.DataFrame(load(eval_file))
        refs = self.data[['index', 'pair', 'answer', 'ocr']].to_dict('records')
        metrics, details = score(refs, data[['index', 'prediction']].to_dict('records'))
        dump(pd.DataFrame(details), get_intermediate_file_path(eval_file, '_results', 'csv'))
        dump(metrics, get_intermediate_file_path(eval_file, '_score', 'json'))
        return metrics
