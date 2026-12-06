from __future__ import annotations

from pathlib import Path
from omegaconf import open_dict

from fongbe.utils import load_config


def load_fongbe_cfg(
    run_name: str | None = None,
    model_name: str | None = None,
    exp_dir: str | None = None,
    stage: str = "stage2",
    tokenizer_dir: str | None = None,
    smoke_test: bool = False,
    encoder_lr: float | None = None,
    warmup_steps: int | None = None,
    min_lr: float | None = None,
    clean: bool = False,
    filtered_ids_jsonl: str | None = None,
    max_epochs: int | None = None,
    steps_per_epoch: int | None = None,
    save_top_k: int = 3,
    save_weights_only: bool = True,
    save_last: bool = True,
    outlier_sigma: float | None = None,
):
    repo_root = Path(__file__).parents[3].resolve()
    default_tok = (
        "tokenizers/tokenizer_spe_unigram_v1024"
        if stage == "stage1"
        else "tokenizers/tokenizer_spe_unigram_v512"
    )
    tok_path = Path(tokenizer_dir) if tokenizer_dir else (repo_root / default_tok)

    config = load_config.load_finetune_config()
    config = load_config.add_tokenizer(config, str(tok_path), "bpe")
    config = load_config.add_data(config, "nolimitsxl/osusu", ["zindi_fon"])

    config.model.train_ds.max_duration = 60.0
    config.model.train_ds.min_duration = 0.3
    config.model.validation_ds.max_duration = 60.0

    with open_dict(config.model):
        config.model.train_ds.batch_duration = 48.0 if stage == "stage2" else 60.0
        if "joint" not in config.model or config.model.joint is None:
            config.model.joint = {}
        config.model.joint.fused_batch_size = 1
        config.model.joint.fuse_loss_wer = True

    resolved_name = run_name or (
        "parakeet-tdt-0.6b-fongbe-stage3-clean"
        if clean
        else f"parakeet-tdt-0.6b-fongbe-{stage}"
    )
    config.name = resolved_name
    config.exp_manager.name = resolved_name

    ckpt_params = config.exp_manager.checkpoint_callback_params
    ckpt_params.filename = f"{resolved_name}--{{val_wer:.4f}}-{{step}}"
    ckpt_params.always_save_nemo = False
    ckpt_params.save_nemo_on_train_end = True

    config.model.train_ds.batch_size = 2
    config.model.validation_ds.batch_size = 2
    config.trainer.gradient_clip_val = 1.0

    if clean:
        # Stage 3 cooldown defaults (strictly 512-token vocab, zindi_fon validation)
        config.trainer.accumulate_grad_batches = 8
        config.trainer.max_epochs = int(max_epochs) if max_epochs is not None else 3
        config.model.optim.lr = 3e-5
        config.model.optim.sched.warmup_steps = 200
        config.model.optim.sched.warmup_ratio = None
        config.model.optim.sched.min_lr = 1e-6

        if steps_per_epoch is not None:
            resolved_spe = int(steps_per_epoch)
        else:
            from fongbe.dataprep.clean_dataset import CLEAN_SPLIT_NUM_EXAMPLES
            from fongbe.dataprep.filter_uncertain import load_filtered_ids

            uncertain_n = len(load_filtered_ids(filtered_ids_jsonl)) if filtered_ids_jsonl else 0
            total_n = CLEAN_SPLIT_NUM_EXAMPLES + uncertain_n
            # Global batch = 32 -> micro-batches/step = accumulate_grad_batches (8 * 2 GPUs * 2)
            resolved_spe = max(1, total_n // 32)
        config.trainer.max_steps = config.trainer.max_epochs * resolved_spe
        half_epoch_batches = (resolved_spe // 2) * config.trainer.accumulate_grad_batches
        config.trainer.val_check_interval = max(
            config.trainer.accumulate_grad_batches,
            half_epoch_batches or (resolved_spe * config.trainer.accumulate_grad_batches),
        )
    elif stage == "stage1":
        config.trainer.accumulate_grad_batches = 16
        config.model.optim.lr = 1e-4
        config.model.optim.sched.warmup_steps = 500
        config.model.optim.sched.warmup_ratio = None
        config.model.optim.sched.min_lr = 1e-6
        config.model.spec_augment.freq_width = 20
        config.model.spec_augment.time_masks = 5
        config.model.spec_augment.time_width = 0.04
    else:
        config.trainer.accumulate_grad_batches = 16
        config.model.optim.lr = 4e-5
        config.model.optim.sched.warmup_steps = 500
        config.model.optim.sched.warmup_ratio = None
        config.model.optim.sched.min_lr = 1e-6

    if not clean and (max_epochs is not None or steps_per_epoch is not None):
        if max_epochs is not None:
            config.trainer.max_epochs = int(max_epochs)
        cur_spe = int(steps_per_epoch) if steps_per_epoch is not None else (
            config.trainer.max_steps // max(1, config.trainer.max_epochs)
        )
        config.trainer.max_steps = config.trainer.max_epochs * cur_spe

    resolved_steps_per_epoch = config.trainer.max_steps // max(1, config.trainer.max_epochs)
    config.trainer.limit_train_batches = (
        resolved_steps_per_epoch * config.trainer.accumulate_grad_batches
    )
    if not clean and stage != "stage1":
        if resolved_steps_per_epoch >= 2 and resolved_steps_per_epoch % 2 == 0:
            config.trainer.val_check_interval = (
                (resolved_steps_per_epoch // 2) * config.trainer.accumulate_grad_batches
            )
        else:
            config.trainer.val_check_interval = config.trainer.limit_train_batches

    if smoke_test:
        config.trainer.max_epochs = 1
        config.trainer.max_steps = 20
        config.trainer.val_check_interval = 10
        config.trainer.log_every_n_steps = 5
        config.trainer.limit_val_batches = 5
        config.model.optim.sched.warmup_steps = 5
        config.model.optim.sched.warmup_ratio = None
        resolved_steps_per_epoch = config.trainer.max_steps // max(1, config.trainer.max_epochs)
        config.trainer.limit_train_batches = (
            resolved_steps_per_epoch * config.trainer.accumulate_grad_batches
        )

    if encoder_lr is not None:
        config.model.optim.lr = float(encoder_lr)
    if warmup_steps is not None:
        config.model.optim.sched.warmup_steps = int(warmup_steps)
        config.model.optim.sched.warmup_ratio = None
    if min_lr is not None:
        config.model.optim.sched.min_lr = float(min_lr)

    for ds_cfg in (config.model.train_ds, config.model.validation_ds):
        ds_cfg.num_workers = 0
        ds_cfg.pin_memory = False
    config.model.train_ds.shuffle_n = 256

    config.exp_manager.exp_dir = None
    config.exp_manager.explicit_log_dir = exp_dir
    with open_dict(config.exp_manager):
        config.exp_manager.create_preemption_callback = False

    # Top-K checkpoints use save_weights_only=True (~2.4 GB each vs ~7.4 GB with optimizer states).
    # When save_weights_only=True, save_last=True is handled by a dedicated full last.ckpt callback
    # in train_fongbe() so only 1 full checkpoint is kept on disk at a time.
    config.exp_manager.checkpoint_callback_params.save_top_k = int(save_top_k)
    config.exp_manager.checkpoint_callback_params.save_weights_only = bool(save_weights_only)
    config.exp_manager.checkpoint_callback_params.save_last = (
        False if bool(save_weights_only) else bool(save_last)
    )

    resolved_outlier_sigma = (
        outlier_sigma
        if outlier_sigma is not None
        else (3.0 if (stage == "stage1" and not clean) else None)
    )
    with open_dict(config):
        config.outlier_sigma = (
            float(resolved_outlier_sigma)
            if resolved_outlier_sigma is not None and float(resolved_outlier_sigma) > 0
            else None
        )

    if model_name:
        config.init_from_pretrained_model = model_name

    return config
