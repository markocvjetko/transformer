import random

import torch
from lightning.pytorch.callbacks import Callback

from src.datasets.next_token import NextTokenPredictionDataset
from src.eval.cloze_eval import cloze_fn


class ClozeEvalCallback(Callback):
    def __init__(
        self,
        eval_dataset: NextTokenPredictionDataset,
        dataset_parse_fn,
        tokenizer,
        eval_name: str,
        pad_token_id=0,
        max_samples = None,
    ):
        super().__init__()
        self.eval_dataset = eval_dataset
        self.pad_token_id = pad_token_id
        self.max_samples = max_samples
        idx = list(range(len(eval_dataset)))
        if max_samples is not None and len(idx) > max_samples:
            idx = random.Random(0).sample(idx, max_samples)
        self.samples = [dataset_parse_fn(eval_dataset[i], tokenizer) for i in idx]
        self.eval_name = eval_name

    def on_validation_epoch_end(self, trainer, pl_module):

        shard = self.samples[trainer.global_rank :: trainer.world_size]
        total_correct = 0
        total = 0
        for question, answers, correct in shard:
            total_correct += cloze_fn(
                question, answers, correct, self.pad_token_id, pl_module.transformer, pl_module.device
            )
            total += 1
        stats = torch.tensor([total_correct, total], device=pl_module.device)
        stats = trainer.strategy.reduce(stats, reduce_op="sum")
        acc = stats[0] / stats[1]
        pl_module.log(f"val_cloze {self.eval_name}", acc, sync_dist=False)


class TranslateEvalCallback(Callback):
    def __init__():
        raise NotImplementedError("TranslateEvalCallback is not implemented yet.")