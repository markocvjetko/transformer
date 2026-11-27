import os
import sys
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import lightning.pytorch.callbacks.throughput_monitor as tm_module
import numpy as np
import torch
import torch._inductor.config
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint, ThroughputMonitor
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from lightning.pytorch.profilers import PyTorchProfiler
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import II, OmegaConf
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.profiler import ProfilerActivity, schedule
from torch.utils.data import DataLoader, Dataset

import lightning as L
import wandb
from datasets import load_dataset, load_from_disk
from src.datasets.evals import eval_parsing_revised
from src.datasets.next_token import NextTokenPredictionDataset
from src.datasets.token_mixture import MixDataset, RandomAccessMixDataset
from src.eval.cloze_eval import cloze_fn
from src.lightning.lit_gpt import LitGPT
from src.lightning.utils.cloze_callback import ClozeEvalCallback
from src.lightning.utils.gradnorm_logger import GradNormLogger
from src.lightning.utils.translate_callback import TranslateEvalCallback
from src.metrics.metrics import BitsPerByte
from src.models.lm import DecoderLM
from src.tokenizers.BPE import BytePairEncoding
from src.utils import paths

print("lightning version:", L.__version__)
print("toch version", torch.__version__)
torch.set_float32_matmul_precision("medium")
torch._inductor.config.coordinate_descent_tuning = True

PARSERS = {
    "eu-mmlu-hr": eval_parsing_revised.parse_eu_mmlu_hr,
    "eu-mmlu-en": eval_parsing_revised.parse_eu_mmlu_en,
    "belebele-hr": eval_parsing_revised.parse_belebele_hr,
    "belebele-en": eval_parsing_revised.parse_belebele_en,
    "copa-hr": eval_parsing_revised.parse_copa_hr,
    "copa-en": eval_parsing_revised.parse_copa_en,
    "flores-bs-en": eval_parsing_revised.parse_flores_bs_en,
    "flores-en-bs": eval_parsing_revised.parse_flores_en_bs,
    "flores-hr-en": eval_parsing_revised.parse_flores_hr_en,
    "flores-en-hr": eval_parsing_revised.parse_flores_en_hr,
}

def load_eval_dataset(path):
    path = Path(path)
    return load_from_disk(path) if (path / "dataset_dict.json").exists() else load_dataset(str(path))


@dataclass
class TokenizerConfig:
    path: Path = paths.EXPERIMENTS_DIR / "1B-model/hr_en_bs_tokenizer_48000_revised"


@dataclass
class ModelConfig:
    vocab_size: int = II("..vocab_size")
    seq_len: int = II("..seq_len")
    d_model: int = 256
    d_ff: int = 1024
    n_heads: int = 8
    use_gqa: bool = True
    gqa_factor: int = 2
    N: int = 6
    p_dropout: float = 0.0
    pos_emb_type: str = "rope"  # rope or learned
    rope_base: int = 10_000
    norm_type: str = "rms"  # rms or layer
    ff_type: str = "swiglu"  # swiglu or gelu
    use_bias: bool = False
    intra_doc_mask: bool = True
    compile_model: bool = False
    compile_mode: str = "default"  # "default"
    compile_loss: bool = True
    fused_ce: bool = False
    use_torch_sdpa: bool = True


@dataclass
class OptimizerConfig:
    name: str = "adamw"  # adamw only
    kwargs: dict[str, Any] = field(
        default_factory=lambda: {
            "lr": 1e-4,
            "weight_decay": 0.01,
            "fused": True,
        }
    )


@dataclass
class LRSchedulerConfig:
    name: str = "wsd"  # wsd or constant
    kwargs: dict[str, Any] = field(
        default_factory=lambda: {
            "max_iters": -1,  ### THIS IS COMPUTED ONCE THE EFFECTIVE BATCH SIZE IS KNOWN
            "warmup_ratio": 0.15,
            "decay_ratio": 0.15,
            "min_lr_ratio": 0.1,
        }
    )


### TRAINER CALLBACKS
@dataclass
class CheckpointConfig:
    enabled: bool = False
    save_dir: str | None = II("..save_dir")
    save_top_k: int = 3
    save_last: bool = True
    every_n_train_steps: int = 50
    save_every_n_steps: int | None = None  # also refresh last.ckpt every n optimizer steps (None: only on val)
    train_step_ratio: float = 0.25
    monitor: str = "val_loss"
    mode: str = "min"


@dataclass
class EarlyStoppingConfig:
    enabled: bool = False
    monitor: str = "val_loss"
    mode: str = "min"
    patience: int = 10


@dataclass
class GradNormLoggerConfig:
    enabled: bool = False


@dataclass
class ThroughputMonitorConfig:
    enabled: bool = True
    max_flops: float = (
        82.0e12  # mi250 bf16 = 191.5e12    4000ada = 134.5e12 (official) 82.0e12(clock speed of the laptop gpu)
    )


@dataclass
class WandbConfig:
    enabled: bool = True
    project: str = "1B-local-testing"
    group: str | None = None
    name: str | None = None
    log_freq: int = 25


### TRAINER
@dataclass
class TrainerConfig:
    max_tokens: int = 100_000_000
    accelerator: str = "gpu"
    precision: str = "bf16-mixed"
    devices: int = -1  # -1 uses all available
    num_nodes: int = 1
    strategy: str = "auto"  # auto, ddp, ddp_tuned, ddp_tuned_fp32
    ddp_timeout_min: int = 10  # ddp_tuned*: a hung collective kills the job after this (torch default 30)
    accumulate_grad_batches: int = 16
    gradient_clip_val: float | None = 0.5
    log_every_n_steps: int = 25
    val_check_interval: float = 0.25  # max_steps * val_check_interval
    limit_val_batches: int | None = 100
    resume_from: str | None = None  # None, path to .ckpt, or "last" to auto-pick
    profiler: str | None = None


@dataclass
class TrainDatasetConfig:
    type: str = "planned"  # random_access or planned
    seed: int = 42
    paths: list[Path] = field(
        default_factory=lambda: [
            paths.DATA_DIR / "processed/1B-model-vocab-48000/fineweb-2-bos/tokenized_shuffled.npy",
            paths.DATA_DIR / "processed/1B-model-vocab-48000/fineweb-2-hrv/tokenized_shuffled.npy",
            paths.DATA_DIR / "processed/1B-model-vocab-48000/fineweb-edu-10BT/tokenized_shuffled.npy",
        ]
    )
    weights: list[float] = field(
        default_factory=lambda: [
            0.33,
            0.33,
            0.1,
        ]
    )
    seq_len: int = II("..seq_len")

    shuffle: bool = False
    num_workers: int = 8
    batch_size: int = 160


@dataclass
class ValDatasetConfig:
    paths: list[Path] = field(
        default_factory=lambda: [
            paths.DATA_DIR / "processed/1B-model-vocab-48000/wikipedia-hr-20231101/tokenized_shuffled.npy",
            paths.DATA_DIR / "processed/1B-model-vocab-48000/wikipedia-en-20231101/tokenized_shuffled.npy",
            paths.DATA_DIR / "processed/1B-model-vocab-48000/wikipedia-bs-20231101/tokenized_shuffled.npy",
        ]
    )
    names: list[str] = field(default_factory=lambda: ["wikipedia_hr", "wikipedia_en", "wikipedia_bs"])
    seq_len: int = II("..seq_len")


@dataclass
class ValClozeDatasetConfig:
    names: list[str] = field(  # parser looked up in PARSERS by name
        default_factory=lambda: ["eu-mmlu-hr", "eu-mmlu-en", "belebele-hr", "belebele-en", "copa-hr", "copa-en"]
    )
    paths: list[Path] = field(
        default_factory=lambda: [
            paths.DATA_DIR / "raw/eu-mmlu-hr",
            paths.DATA_DIR / "raw/eu-mmlu-en",
            paths.DATA_DIR / "raw/belebele-hr",
            paths.DATA_DIR / "raw/belebele-en",
            paths.DATA_DIR / "raw/copa-hr",
            paths.DATA_DIR / "raw/copa-en",
        ]
    )
    max_samples: int | None = 1000


@dataclass
class ValTranslateDatasetConfig:
    names: list[str] = field(  # parser looked up in PARSERS by name
        default_factory=lambda: ["flores-bs-en", "flores-en-bs", "flores-hr-en", "flores-en-hr"]
    )
    paths: list[Path] = field(
        default_factory=lambda: [
            paths.DATA_DIR / "raw/flores-bs-en",
            paths.DATA_DIR / "raw/flores-bs-en",
            paths.DATA_DIR / "raw/flores-en-hr",
            paths.DATA_DIR / "raw/flores-en-hr",
        ]
    )
    max_samples: int | None = 200
    max_new_tokens: int = 128


@dataclass
class Config:
    project_name: str = "1B-local-testing"
    save_dir: Path | None = paths.EXPERIMENTS_DIR / "1B-local-testing"

    seq_len: int = 128
    vocab_size: int = 48000

    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    lr_scheduler: LRSchedulerConfig = field(default_factory=LRSchedulerConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    throughput_monitor: ThroughputMonitorConfig = field(default_factory=ThroughputMonitorConfig)
    grad_norm_logger: GradNormLoggerConfig = field(default_factory=GradNormLoggerConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    train_dataset: TrainDatasetConfig = field(default_factory=TrainDatasetConfig)
    val_dataset: ValDatasetConfig = field(default_factory=ValDatasetConfig)
    val_cloze_dataset: ValClozeDatasetConfig = field(default_factory=ValClozeDatasetConfig)
    val_translate_dataset: ValTranslateDatasetConfig = field(default_factory=ValTranslateDatasetConfig)


# resolves ${paths:DATA_DIR} / ${paths:EXPERIMENTS_DIR} in yaml configs
OmegaConf.register_resolver("paths", lambda name: str(getattr(paths, name)), replace=True)


def load_config(config_path: str | None, cli_overrides: list[str] | None = None) -> Config:
    cfg = OmegaConf.structured(Config)  # defaults from dataclass
    if config_path:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(config_path))  # external file overrides
    if cli_overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(cli_overrides))  # CLI overrides last
    return cfg


class Rotated(Dataset):
    """ds[(i + offset) % len(ds)]: the plan rotated by offset without an index array (2 GB per rank at 500B tokens)."""

    def __init__(self, ds, offset):
        self.ds, self.offset = ds, offset

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[(i + self.offset) % len(self.ds)]


def main():
    print("Starting training...")
    # usage: python <script_name>.py experiment.yaml batch_size=128 optimizer.lr=1e-3
    args = sys.argv[1:]
    yaml_path = args[0] if args and "=" not in args[0] else None
    cli_overrides = args[1:] if yaml_path else args
    cfg = load_config(yaml_path, cli_overrides)
    print(OmegaConf.to_yaml(cfg))  # log umjesto printa Logging python modul

    if cfg.train_dataset.type == "random_access":
        ds_train = RandomAccessMixDataset(
            cfg.train_dataset.paths,
            cfg.train_dataset.weights,
            cfg.train_dataset.seq_len,
        )
    elif cfg.train_dataset.type == "planned":
        ds_train = MixDataset(
            cfg.train_dataset.paths,
            cfg.seq_len,
            cfg.trainer.max_tokens // cfg.seq_len,
            cfg.train_dataset.weights,
            cfg.train_dataset.seed,
        )
        # NOTE: resume with the saving run's grad accum (or larger): Lightning restores the epoch's micro-batch count,
        # so a smaller accum ends the epoch before max_steps and replays the plan from the rotated start
        if cfg.trainer.resume_from:  # rotate the plan so a resumed run starts where the checkpoint left off
            ckpt = cfg.trainer.resume_from
            ckpt = Path(cfg.checkpoint.save_dir) / "last.ckpt" if ckpt == "last" else Path(ckpt).expanduser()
            global_step = torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)["global_step"]
            world_size = (
                cfg.trainer.devices if cfg.trainer.devices > 0 else torch.cuda.device_count()
            ) * cfg.trainer.num_nodes
            offset = global_step * cfg.trainer.accumulate_grad_batches * cfg.train_dataset.batch_size * world_size
            ds_train = Rotated(ds_train, offset)

    else:
        raise ValueError("unknown dataset mode")

    ds_val = [NextTokenPredictionDataset(path, cfg.val_dataset.seq_len) for path in cfg.val_dataset.paths]

    def collate_fn(batch: list[np.ndarray]):
        return torch.from_numpy(np.stack(batch).astype(np.int32))  # one copy; pinned and moved at 4 bytes/token

    dataloader_train = DataLoader(
        ds_train,
        batch_size=cfg.train_dataset.batch_size,
        num_workers=cfg.train_dataset.num_workers,
        shuffle=cfg.train_dataset.shuffle,
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )

    # Sample a single element from the DataLoader and print its shape
    sample_batch = next(iter(dataloader_train))
    print(f"Sample batch shape: {sample_batch.shape}")

    dataloader_val = [
        DataLoader(
            ds,
            batch_size=cfg.train_dataset.batch_size,
            num_workers=cfg.train_dataset.num_workers,
            shuffle=False,
            collate_fn=collate_fn,
            drop_last=True,
            pin_memory=True,
            prefetch_factor=4,
            persistent_workers=False,  # free their memory before the post-validation save, which can OOM after a resume
        )
        for ds in ds_val
    ]

    L.seed_everything(cfg.train_dataset.seed)  # same init across runs, so mixture ablations compare like with like
    model = DecoderLM(
        vocab_size=cfg.model.vocab_size,
        seq_len=cfg.model.seq_len,
        d_model=cfg.model.d_model,
        d_ff=cfg.model.d_ff,
        n_heads=cfg.model.n_heads,
        N=cfg.model.N,
        p_dropout=cfg.model.p_dropout,
        intra_doc_mask=cfg.model.intra_doc_mask,
        pos_emb_type=cfg.model.pos_emb_type,
        rope_base=cfg.model.rope_base,
        norm_type=cfg.model.norm_type,
        ff_type=cfg.model.ff_type,
        use_bias=cfg.model.use_bias,
        use_gqa=cfg.model.use_gqa,
        gqa_factor=cfg.model.gqa_factor,
        use_torch_sdpa=cfg.model.use_torch_sdpa,
    )

    if cfg.model.compile_model:
        model = torch.compile(model, mode=cfg.model.compile_mode)

    tokenizer = BytePairEncoding.from_file(cfg.tokenizer.path)
    bits_per_byte = BitsPerByte(tokenizer.vocab, tokenizer._special_vocab)

    num_devices = cfg.trainer.devices if cfg.trainer.devices > 0 else torch.cuda.device_count()
    print(f"[DEBUG] batch_size: {cfg.train_dataset.batch_size}")
    print(f"[DEBUG] seq_len: {cfg.train_dataset.seq_len}")
    print(f"[DEBUG] num_devices: {num_devices} (max(1, num_devices) = {max(1, num_devices)})")
    print(f"[DEBUG] accumulate_grad_batches: {cfg.trainer.accumulate_grad_batches}")

    tokens_per_batch = (
        cfg.train_dataset.batch_size * cfg.train_dataset.seq_len * max(1, num_devices) * cfg.trainer.num_nodes
    )
    tokens_per_optim_step = tokens_per_batch * cfg.trainer.accumulate_grad_batches
    print(f"[DEBUG] eff_tok_per_batch: {tokens_per_optim_step}")
    max_steps = cfg.trainer.max_tokens // tokens_per_optim_step
    cfg.lr_scheduler.kwargs["max_iters"] = max_steps

    lit_model = LitGPT(
        transformer=model,
        optim_name=cfg.optimizer.name,
        optim_kwargs=cfg.optimizer.kwargs,
        lr_scheduler_name=cfg.lr_scheduler.name,
        lr_scheduler_kwargs=cfg.lr_scheduler.kwargs,
        bits_per_byte=bits_per_byte,
        val_dataset_names=cfg.val_dataset.names,
        compile_loss=cfg.model.compile_loss,
        compile_mode=cfg.model.compile_mode,
        fused_ce=cfg.model.fused_ce,
    )
    callbacks = []
    callbacks.append(LearningRateMonitor(logging_interval="step"))
    if cfg.checkpoint.enabled:
        callbacks.append(
            ModelCheckpoint(
                dirpath=cfg.checkpoint.save_dir,
                save_top_k=cfg.checkpoint.save_top_k,
                save_last=cfg.checkpoint.save_last,
                save_on_train_epoch_end=False,
                every_n_epochs=1,
                monitor=cfg.checkpoint.monitor,
                mode=cfg.checkpoint.mode,
            )
        )
        if cfg.checkpoint.save_every_n_steps:  # save_top_k=0: writes only last.ckpt, overwriting it each time
            callbacks.append(
                ModelCheckpoint(
                    dirpath=cfg.checkpoint.save_dir,
                    save_top_k=0,
                    save_last=True,
                    every_n_train_steps=cfg.checkpoint.save_every_n_steps,
                )
            )

    for name, path in zip(cfg.val_cloze_dataset.names, cfg.val_cloze_dataset.paths):
        ds = load_eval_dataset(path)
        split = "test" if "test" in ds else "validation" if "validation" in ds else "train"
        callbacks.append(
            ClozeEvalCallback(
                ds[split],
                PARSERS[name],
                tokenizer,
                name,
                pad_token_id=tokenizer._special_vocab["<PAD>"],
                max_samples=cfg.val_cloze_dataset.max_samples,
            )
        )

    for name, path in zip(cfg.val_translate_dataset.names, cfg.val_translate_dataset.paths):
        ds = load_eval_dataset(path)
        split = "test" if "test" in ds else "validation" if "validation" in ds else "train"
        callbacks.append(
            TranslateEvalCallback(
                ds[split],
                PARSERS[name],
                tokenizer,
                name,
                max_samples=cfg.val_translate_dataset.max_samples,
                max_new_tokens=cfg.val_translate_dataset.max_new_tokens,
            )
        )

    if cfg.early_stopping.enabled:
        callbacks.append(
            EarlyStopping(
                monitor=cfg.early_stopping.monitor,
                mode=cfg.early_stopping.mode,
                patience=cfg.early_stopping.patience,
            )
        )
    if cfg.throughput_monitor.enabled:
        tm_module.get_available_flops = lambda *a, **k: cfg.throughput_monitor.max_flops  # MI250X GCD, bf16

        m = cfg.model
        n_params = sum(p.numel() for p in model.parameters())
        flops_per_token = 6 * n_params + 12 * m.N * m.d_model * m.seq_len
        lit_model.flops_per_batch = flops_per_token * cfg.train_dataset.batch_size * cfg.train_dataset.seq_len

        callbacks.append(
            ThroughputMonitor(
                batch_size_fn=lambda batch: batch.size(0),
                length_fn=lambda batch: batch[:, :-1].numel(),
                window_size=100,
            )
        )


    if cfg.grad_norm_logger.enabled:
        callbacks.append(GradNormLogger())

    loggers = []
    loggers.append(
        CSVLogger(save_dir=cfg.save_dir),
    )
    if cfg.wandb.enabled:
        wandb_logger = WandbLogger(
            project=cfg.wandb.project,
            group=cfg.wandb.group,
            name=cfg.wandb.name,
            save_dir=cfg.save_dir,
            offline=os.environ.get("WANDB_MODE", "online") == "offline",
        )
        wandb_logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
        loggers.append(wandb_logger)

    if cfg.trainer.profiler == "pytorch":
        profiler = PyTorchProfiler(
            dirpath=cfg.save_dir,
            filename="perf",
            export_to_chrome=True,
            record_module_names=True,
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=1, warmup=1, active=3, repeat=1),
            record_shapes=True,
            profile_memory=False,
            with_stack=False,
            with_flops=False,
        )
    else:
        profiler = None

    if cfg.trainer.strategy in ("ddp_tuned", "ddp_tuned_fp32"):
        strategy = DDPStrategy(
            gradient_as_bucket_view=True,  # no extra gradient copy into the comm buckets
            # graph never changes; lets DDP skip per-step bookkeeping. Off with grad accumulation:
            # static_graph + no_sync trips an INTERNAL ASSERT (expect_autograd_hooks_) in the DDP reducer
            static_graph=cfg.trainer.accumulate_grad_batches == 1,
            bucket_cap_mb=100,  # fewer, larger all-reduces (default 25)
            # all-reduce grads in bf16: half the traffic; ddp_tuned_fp32 keeps full-precision grads
            ddp_comm_hook=default_hooks.bf16_compress_hook if cfg.trainer.strategy == "ddp_tuned" else None,
            timeout=timedelta(minutes=cfg.trainer.ddp_timeout_min),
        )
    else:
        strategy = cfg.trainer.strategy

    print(f"Training for {max_steps} optimizer steps")
    print(
        f"Effective token count per batch: {tokens_per_optim_step} "
        f"(batch_size={cfg.train_dataset.batch_size} × "
        f"seq_len={cfg.train_dataset.seq_len} × "
        f"num_devices={num_devices} × "
        f"grad_accum={cfg.trainer.accumulate_grad_batches})"
    )

    trainer = L.Trainer(
        accelerator=cfg.trainer.accelerator,
        max_steps=max_steps,
        devices=cfg.trainer.devices,
        num_nodes=cfg.trainer.num_nodes,
        accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        strategy=strategy,
        precision=cfg.trainer.precision,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        val_check_interval=int(max_steps * cfg.trainer.val_check_interval) * cfg.trainer.accumulate_grad_batches,
        check_val_every_n_epoch=None,
        limit_val_batches=cfg.trainer.limit_val_batches,
        enable_checkpointing=cfg.checkpoint.enabled,
        callbacks=callbacks,
        logger=loggers,
        profiler=profiler,
    )
    try:
        # near the end of main(), replacing the trainer.fit line
        ckpt_path = cfg.trainer.resume_from
        if ckpt_path == "last":
            ckpt_path = "last"  # Lightning resolves this against ModelCheckpoint dirpath
        elif ckpt_path:
            ckpt_path = str(Path(ckpt_path).expanduser().resolve())

        if trainer.is_global_zero:
            Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
            OmegaConf.save(
                config=cfg,
                f=Path(cfg.save_dir) / "config.resolved.yaml",
                resolve=True,
            )
        trainer.fit(
            lit_model,
            dataloader_train,
            dataloader_val,
            ckpt_path=ckpt_path,
            weights_only=False,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        run = wandb.run
        if run is not None and os.environ.get("WANDB_MODE", "online") == "online":
            wandb.Api().run(f"{run.entity}/{run.project}/{run.id}").delete()
        raise
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
