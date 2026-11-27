import random

import sacrebleu
import torch
from lightning.pytorch.callbacks import Callback


def greedy_translate(model, prompt, eos_id, max_new_tokens, device):
    x = torch.tensor([prompt], device=device)
    for _ in range(max_new_tokens):
        next_id = model(x)[:, -1].argmax(-1, keepdim=True)
        if next_id.item() == eos_id:
            break
        x = torch.cat((x, next_id), dim=1)
    return x[0, len(prompt) :].tolist()


class TranslateEvalCallback(Callback):
    def __init__(self, eval_dataset, dataset_parse_fn, tokenizer, eval_name, max_samples=None, max_new_tokens=128):
        super().__init__()
        idx = list(range(len(eval_dataset)))
        if max_samples is not None and len(idx) > max_samples:
            idx = random.Random(0).sample(idx, max_samples)
        self.samples = [dataset_parse_fn(eval_dataset[i], tokenizer) for i in idx]  # (prompt_ids, reference_text)
        self.tokenizer = tokenizer
        self.eos_id = tokenizer._special_vocab["<EOS>"]
        self.eval_name = eval_name
        self.max_new_tokens = max_new_tokens

    def on_validation_epoch_end(self, trainer, pl_module):
        shard = self.samples[trainer.global_rank :: trainer.world_size]
        stats = torch.zeros(2, device=pl_module.device)  # sum of sentence chrF, count
        for prompt, reference in shard:
            out = greedy_translate(pl_module.transformer, prompt, self.eos_id, self.max_new_tokens, pl_module.device)
            hypothesis = self.tokenizer.decode(out)
            stats[0] += sacrebleu.sentence_chrf(hypothesis, [reference]).score
            stats[1] += 1
        stats = trainer.strategy.reduce(stats, reduce_op="sum")
        pl_module.log(f"val_chrf {self.eval_name}", stats[0] / stats[1], sync_dist=False)
