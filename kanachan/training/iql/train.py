#!/usr/bin/env python3

import re
from contextlib import ExitStack
import datetime
import json
import math
from pathlib import Path
import os
import logging
import sys
from typing import Any
from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.core.hydra_config import HydraConfig
from tensordict import TensorDict  # type: ignore
from tensordict.nn import TensorDictModule, TensorDictSequential  # type: ignore
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.amp.grad_scaler import GradScaler
from torch.distributed import (
    init_process_group,
    broadcast,
    ReduceOp,
    all_reduce,
)
from torch.optim.optimizer import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.tensorboard.writer import SummaryWriter
import kanachan.training.iql.config  # pylint: disable=unused-import  # noqa: F401
from kanachan.constants import MAX_NUM_ACTION_CANDIDATES
from kanachan.training.common import (
    get_distributed_environment,
    average_tensor,
    with_last,
    rescale_gradients,
    is_gradient_nonfinite,
    backoff_gradient_scale,
    get_gradient,
)
from kanachan.training.core.offline_rl import DataLoader, EpisodeReplayBuffer
from kanachan.training.core.checkpoint import (
    SnapshotWriter,
    TrainingState,
    load_training_state,
    save_training_state,
)
from kanachan.training.core.progress import TrainingProgress
from kanachan.training.core.optimizers import (
    consolidate_optimizer_state,
    move_optimizer_state,
    validate_optimizer_parameter_coverage,
)


def _normalize_rewrite_arg(val: str | int | None, mapping: dict[str, int], *, upper: int, name: str) -> int | None:
    if isinstance(val, str):
        val = mapping[val]
    if val is not None and not 0 <= int(val) <= upper:
        raise RuntimeError(f"{val}: `{name}` must be an integer within [0, {upper}].")
    return int(val) if val is not None else None


def _build_optional_scheduler(
    optimizer: Optimizer, optimizer_config: Any
) -> LRScheduler | None:
    return _config.optimizer.build_scheduler(optimizer, optimizer_config)


def _validate_stage2_start(config: DictConfig) -> None:
    if (
        config.bc_initial_model is None and config.resume_from is None
        and not getattr(config, "allow_from_scratch", False)
    ):
        raise ValueError(
            "v2_joint requires bc_initial_model or resume_from. Set allow_from_scratch=true "
            "only for an intentional cold start."
        )
    warmup = config.warmup_transitions
    if (
        getattr(config, "sampling_mode", "shuffle") == "shuffle"
        and not getattr(config, "prefill_full_pass", False)
        and warmup is not None and warmup < config.batch_size <= config.replay_buffer_size
    ):
        logging.warning("Shuffle warmup_transitions=%d < batch_size=%d limits initial mixing.",
                        warmup, config.batch_size)


def _validate_payoff_scale(weights, *, allow_unscaled_payoffs: bool) -> None:
    from kanachan.structured_v2 import validate_reward_weights

    weights = validate_reward_weights(weights)
    if not allow_unscaled_payoffs and max(abs(w) for w in weights) > 5.0:
        raise ValueError(
            "Large reward_weights can saturate default AWR at advantage ~1.0. Normalize "
            "rank payoffs to O(1) or explicitly set allow_unscaled_payoffs=true."
        )


def run_joint_v2_iql(
    config: DictConfig,
    *,
    world_size: int,
    rank: int,
    local_rank: int,
    device: torch.device,
    dtype: torch.dtype,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    """Production Stage-2/3 Joint Structured V2 IQL training entrypoint."""
    from kanachan.nn.structured_dual_decoder import StructuredActionHead, StructuredDualDecoder
    from kanachan.nn.structured_iql import JointStructuredIQLModule
    from kanachan.training.grp import FrozenGRP, load_frozen_grp
    from kanachan.training.iql.joint_v2 import (
        build_joint_iql_optimizer,
        build_joint_iql_recipe,
        expected_inactive_iql_param_ids,
        save_joint_iql_checkpoint,
        train_joint_iql_batches,
    )
    from kanachan.training.iql.streaming_v2 import StreamingIQLDataset

    if config.encoder.architecture != "structured_dual_v2":
        raise ValueError(
            f"training_mode='v2_joint' requires encoder.architecture='structured_dual_v2', "
            f"got {config.encoder.architecture!r}."
        )
    if config.initial_model_prefix is not None or config.initial_model_index is not None:
        raise ValueError(
            "training_mode='v2_joint' uses resume_from=<ckpt.pt>, not initial_model_prefix/initial_model_index."
        )
    if config.encoder.load_from is not None or config.decoder.load_from is not None:
        raise ValueError(
            "training_mode='v2_joint' uses bc_initial_model or resume_from, not legacy encoder.load_from/decoder.load_from."
        )
    if not bool(config.contiguous_training_data):
        raise ValueError("training_mode='v2_joint' requires contiguous_training_data=True.")
    if int(config.replay_buffer_size or 0) < 1:
        raise ValueError(
            f"training_mode='v2_joint' requires replay_buffer_size >= 1, got {config.replay_buffer_size}."
        )
    if int(config.target_update_interval) != 1:
        raise ValueError(
            f"training_mode='v2_joint' performs Polyak EMA on every valid optimizer step (target_update_interval=1), got {config.target_update_interval}."
        )
    if int(config.prefetch_batches) < 0:
        raise ValueError(f"prefetch_batches must be >= 0, got {config.prefetch_batches}.")
    if not config.double_q_learning:
        raise ValueError("Joint IQL requires two critics; double_q_learning=false is not supported.")
    if not math.isfinite(config.discount_factor) or not 0.0 <= config.discount_factor <= 1.0:
        raise ValueError(f"Invalid discount_factor={config.discount_factor}.")
    if not math.isfinite(config.expectile) or not 0.0 < config.expectile < 1.0:
        raise ValueError(f"Invalid expectile={config.expectile}.")
    if not math.isfinite(config.final_rank_weight) or config.final_rank_weight < 0.0:
        raise ValueError(f"Invalid final_rank_weight={config.final_rank_weight}.")
    mc_value_weight = float(getattr(config, "mc_value_weight", 0.0))
    awr_warmup_steps = int(getattr(config, "awr_warmup_steps", 0))
    zero_init_critics = bool(getattr(config, "zero_init_critics", True))
    if not math.isfinite(mc_value_weight) or mc_value_weight < 0.0:
        raise ValueError("mc_value_weight must be finite and nonnegative.")
    if awr_warmup_steps < 0:
        raise ValueError("awr_warmup_steps must be nonnegative.")
    if not math.isfinite(config.kl_coef) or config.kl_coef < 0.0:
        raise ValueError(f"Invalid kl_coef={config.kl_coef}.")
    if not math.isfinite(config.awr_inv_temp_beta) or config.awr_inv_temp_beta <= 0.0:
        raise ValueError(f"Invalid awr_inv_temp_beta={config.awr_inv_temp_beta}.")
    if not math.isfinite(config.awr_max_weight) or config.awr_max_weight <= 0.0:
        raise ValueError(f"Invalid awr_max_weight={config.awr_max_weight}.")
    if not math.isfinite(config.decoder1_lr_scale) or float(config.decoder1_lr_scale) < 0.0:
        raise ValueError(
            f"decoder1_lr_scale must be finite and non-negative, got {config.decoder1_lr_scale}."
        )
    critic_lr_scale = float(getattr(config, "critic_lr_scale", 1.0))
    if not math.isfinite(critic_lr_scale) or critic_lr_scale <= 0.0:
        raise ValueError(
            f"critic_lr_scale must be finite and positive, got {critic_lr_scale}."
        )
    if (
        (float(config.kl_coef) > 0.0 or bool(config.keep_bc_anchor))
        and config.bc_initial_model is None
        and config.resume_from is None
    ):
        raise ValueError(
            "kl_coef > 0 or keep_bc_anchor=True requires bc_initial_model (or resume_from) to anchor against."
        )
    if not math.isfinite(config.quantile_cql_alpha) or float(config.quantile_cql_alpha) < 0.0:
        raise ValueError(f"Invalid quantile_cql_alpha={config.quantile_cql_alpha}.")
    if float(config.quantile_cql_alpha) > 0.0 and not bool(config.use_cql_quantile_head):
        raise ValueError("quantile_cql_alpha > 0 requires use_cql_quantile_head=True.")
    if not math.isfinite(config.cql_temperature) or float(config.cql_temperature) < 1e-6:
        raise ValueError(
            f"Invalid cql_temperature={config.cql_temperature}; must be finite and >= 1e-6."
        )
    if int(config.num_quantiles) < 1:
        raise ValueError(f"num_quantiles must be >= 1, got {config.num_quantiles}.")
    qr_loss_weight = getattr(config, "qr_loss_weight", None)
    if qr_loss_weight is None:
        qr_loss_weight = 1.0 / int(config.num_quantiles) if config.use_cql_quantile_head else 1.0
    if not math.isfinite(qr_loss_weight) or qr_loss_weight < 0.0:
        raise ValueError("qr_loss_weight must be finite and nonnegative.")
    if not math.isfinite(config.target_update_rate) or not 0.0 < config.target_update_rate <= 1.0:
        raise ValueError(f"Invalid target_update_rate={config.target_update_rate}.")
    if config.batch_size <= 0 or config.gradient_accumulation_steps <= 0:
        raise ValueError("batch_size and gradient_accumulation_steps must be positive.")
    if not math.isfinite(config.q_max_gradient_norm) or config.q_max_gradient_norm <= 0.0:
        raise ValueError("q_max_gradient_norm must be positive.")
    if not math.isfinite(config.v_max_gradient_norm) or float(config.v_max_gradient_norm) <= 0.0:
        raise ValueError(f"Invalid v_max_gradient_norm={config.v_max_gradient_norm}.")
    if not math.isclose(
        float(config.v_max_gradient_norm),
        float(config.q_max_gradient_norm),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "v2_joint uses a single shared gradient clip norm; set v_max_gradient_norm == q_max_gradient_norm."
        )
    num_workers = getattr(config, "num_workers", None)
    if num_workers is not None and int(num_workers) > 1:
        raise ValueError(
            "v2_joint streaming reader supports num_workers <= 1 (single background thread)."
        )
    if bool(config.start_new_epoch):
        raise ValueError(
            "training_mode='v2_joint' does not support start_new_epoch=True; use resume_from."
        )
    _config.decoder.validate_structured_v2_decoder(
        config.decoder, int(config.encoder.dimension)
    )
    if config.snapshot_interval < 0:
        raise ValueError("snapshot_interval must be >= 0.")
    _config.optimizer.validate(config.optimizer)
    if bool(config.optimizer.use_zero):
        raise ValueError("v2_joint does not support optimizer.use_zero=True.")
    if bool(config.optimizer.initialize):
        raise ValueError(
            "training_mode='v2_joint' does not support optimizer.initialize=True; use resume_from."
        )
    if config.optimizer.type != "adamw":
        raise ValueError(
            f"v2_joint requires optimizer.type='adamw', got {config.optimizer.type!r}."
        )
    if config.bc_initial_model is not None and not Path(config.bc_initial_model).is_file():
        raise FileNotFoundError(f"bc_initial_model does not exist: {config.bc_initial_model}")
    if config.resume_from is None and config.max_steps is not None and int(config.max_steps) <= 0:
        raise ValueError(f"max_steps must be positive for a fresh run, got {config.max_steps}.")
    ddp_timeout_seconds = int(getattr(config, "ddp_timeout_seconds", 7200))
    if ddp_timeout_seconds <= 0:
        raise ValueError(
            f"ddp_timeout_seconds must be positive, got {ddp_timeout_seconds}."
        )
    max_nonfinite_steps = getattr(config, "max_nonfinite_steps", None)
    if max_nonfinite_steps is not None and int(max_nonfinite_steps) < 0:
        raise ValueError(
            f"max_nonfinite_steps must be >= 0, got {max_nonfinite_steps}."
        )
    max_consecutive_nonfinite_steps = getattr(
        config, "max_consecutive_nonfinite_steps", 32
    )
    if (
        max_consecutive_nonfinite_steps is not None
        and int(max_consecutive_nonfinite_steps) < 0
    ):
        raise ValueError(
            "max_consecutive_nonfinite_steps must be >= 0, "
            f"got {max_consecutive_nonfinite_steps}."
        )
    verify_source_per_rank = bool(getattr(config, "verify_source_per_rank", False))
    allow_all_terminal_stream = bool(getattr(config, "allow_all_terminal_stream", False))
    require_nonempty_uuid = bool(getattr(config, "require_nonempty_uuid", True))
    require_optimizer_progress = bool(
        getattr(config, "require_optimizer_progress", True)
    )

    _validate_stage2_start(config)
    reward_weights = getattr(config, "reward_weights", None)
    allow_unscaled = bool(getattr(config, "allow_unscaled_payoffs", False))
    if reward_weights is not None:
        _validate_payoff_scale(reward_weights, allow_unscaled_payoffs=allow_unscaled)

    initialized_pg = False
    if world_size >= 2 and not torch.distributed.is_initialized():
        init_process_group(
            backend="nccl" if device.type == "cuda" else "gloo",
            timeout=datetime.timedelta(seconds=ddp_timeout_seconds),
        )
        initialized_pg = True

    dataset = None
    try:
        from kanachan.training.core.dataset_fingerprint import ddp_sync_local_call

        def _load_reward_config() -> tuple[str, FrozenGRP | None, Any, Path | None]:
            frozen_grp: FrozenGRP | None = None
            custom_reward_fn = None
            reward_plugin_path: Path | None = None
            reward_scheme = str(getattr(config, "reward_scheme", "placement"))
            reward_plugin_val = (
                None if OmegaConf.is_missing(config, "reward_plugin") else config.reward_plugin
            )
            if reward_scheme not in ("placement", "round_and_placement", "grp_pbrs", "plugin"):
                raise ValueError(f"Unknown v2_joint reward_scheme={reward_scheme!r}.")
            if reward_scheme == "grp_pbrs":
                if config.grp_checkpoint is None:
                    raise ValueError("reward_scheme='grp_pbrs' requires grp_checkpoint=<path-to-frozen-grp.pt>.")
                if reward_plugin_val is not None:
                    raise ValueError("reward_plugin conflicts with reward_scheme='grp_pbrs'.")
                frozen_grp = load_frozen_grp(Path(config.grp_checkpoint), require_gate=True)
            elif reward_scheme == "plugin":
                if reward_plugin_val is None or not Path(reward_plugin_val).is_file():
                    raise ValueError("reward_scheme='plugin' requires a valid reward_plugin file.")
                if config.grp_checkpoint is not None:
                    raise ValueError("grp_checkpoint conflicts with reward_scheme='plugin'.")
                reward_plugin_path = Path(reward_plugin_val)
                ns: dict[str, Any] = {}
                exec(reward_plugin_path.read_text(encoding="utf-8"), ns)  # noqa: S102
                if "get_reward" not in ns:
                    raise ValueError(f"Reward plugin {reward_plugin_val} does not define `get_reward`.")
                custom_reward_fn = ns["get_reward"]
            else:
                if config.grp_checkpoint is not None:
                    raise ValueError("grp_checkpoint was supplied without reward_scheme='grp_pbrs'.")
                if reward_plugin_val is not None:
                    raise ValueError("reward_plugin was supplied without reward_scheme='plugin'.")

            from kanachan.training.grp import FrozenGRPPBRSReward

            if reward_scheme == "grp_pbrs" or isinstance(custom_reward_fn, FrozenGRPPBRSReward):
                if not math.isclose(float(config.discount_factor), 1.0, rel_tol=0.0, abs_tol=1e-9):
                    raise ValueError(
                        "FrozenGRPPBRSReward requires discount_factor=1.0 for exact PBRS telescoping."
                    )
            return reward_scheme, frozen_grp, custom_reward_fn, reward_plugin_path

        reward_scheme, frozen_grp, custom_reward_fn, reward_plugin_path = ddp_sync_local_call(
            _load_reward_config, is_ddp=(world_size >= 2), phase="iql_load_reward_config"
        )

        dataset = StreamingIQLDataset(
            config.training_data,
            batch_size=int(config.batch_size),
            reservoir_size=int(config.replay_buffer_size or 4096),
            warmup_transitions=config.warmup_transitions,
            reward_scheme=reward_scheme,
            reward_fn=custom_reward_fn,
            reward_weights=tuple(reward_weights) if reward_weights is not None else None,
            reward_plugin_path=reward_plugin_path,
            grp=frozen_grp,
            score_unit=float(config.score_unit),
            round_weight=float(config.round_weight),
            discount_factor=float(config.discount_factor),
            rewrite_rooms=config.rewrite_rooms,
            rewrite_grades=config.rewrite_grades,
            seed=int(config.sampler_seed),
            rank=rank,
            world_size=world_size,
            drop_last=bool(config.drop_last),
            suit_augmentation=bool(config.suit_augmentation),
            aug_seed=int(config.aug_seed),
            enable_early_shape_hint=bool(getattr(config.encoder, "enable_early_shape_hint", False)),
            max_prefetch=int(config.prefetch_batches),
            max_games=config.max_games,
            max_batches=config.max_batches,
            allow_all_terminal_stream=allow_all_terminal_stream,
            require_nonempty_uuid=require_nonempty_uuid,
            verify_source_per_rank=verify_source_per_rank,
            prefill_full_pass=bool(getattr(config, "prefill_full_pass", False)),
            sampling_mode=str(getattr(config, "sampling_mode", "shuffle")),
            mask_overridden_skips=bool(getattr(config, "mask_overridden_skips", True)),
        )

        _validate_payoff_scale(dataset.reward_weights, allow_unscaled_payoffs=allow_unscaled)
        output_prefix = Path(HydraConfig.get().runtime.output_dir)

        if world_size >= 2:
            ckpt_dir_holder = [
                str((output_prefix / "snapshots").resolve()) if rank == 0 else ""
            ]
            torch.distributed.broadcast_object_list(ckpt_dir_holder, src=0)
            ckpt_dir = Path(ckpt_dir_holder[0])
        else:
            ckpt_dir = output_prefix / "snapshots"
        ddp_sync_local_call(
            lambda: ckpt_dir.mkdir(parents=True, exist_ok=True) if rank == 0 else None,
            is_ddp=(world_size >= 2),
            phase="iql_mkdir_ckpt_dir",
        )

        module = JointStructuredIQLModule(
            preset=(getattr(config.encoder, "preset", None) or "custom"),
            dimension=int(config.encoder.dimension),
            num_heads=int(config.encoder.num_heads),
            dim_feedforward=(
                int(config.encoder.dim_feedforward)
                if config.encoder.dim_feedforward is not None
                else None
            ),
            n_d1_layers=int(config.encoder.n_d1_layers),
            n_d2_layers=int(config.encoder.n_d2_layers),
            use_rel_bias=bool(config.encoder.use_rel_bias),
            cand_self_attn=bool(config.encoder.cand_self_attn),
            normalize_cand_branches=bool(getattr(config.encoder, "normalize_cand_branches", True)),
            head_type=str(config.encoder.head_type),
            enable_early_shape_hint=bool(getattr(config.encoder, "enable_early_shape_hint", False)),
            reward_weights=dataset.reward_weights,
            rope_base=float(config.encoder.rope_base),
            expectile=float(config.expectile),
            discount_factor=float(config.discount_factor),
            awr_inv_temp_beta=float(config.awr_inv_temp_beta),
            awr_warmup_steps=awr_warmup_steps,
            zero_init_critics=zero_init_critics,
            mc_value_weight=mc_value_weight,
            qr_loss_weight=float(qr_loss_weight),
            awr_max_weight=float(config.awr_max_weight),
            kl_coef=float(config.kl_coef),
            keep_bc_anchor=bool(config.keep_bc_anchor),
            target_ema_tau=float(config.target_update_rate),
            ema_backbone=bool(getattr(config, "ema_backbone", True)),
            mask_overridden_skips=bool(getattr(config, "mask_overridden_skips", True)),
            final_rank=(float(config.final_rank_weight) > 0.0),
            final_rank_weight=float(config.final_rank_weight),
            freeze_decoder1=bool(config.freeze_decoder1),
            freeze_shared_tile_emb=config.freeze_shared_tile_emb,
            use_cql_quantile_head=bool(config.use_cql_quantile_head),
            num_quantiles=int(config.num_quantiles),
            qr_double_q=bool(config.qr_double_q),
            quantile_cql_alpha=float(config.quantile_cql_alpha),
            cql_temperature=float(config.cql_temperature),
            checkpointing=bool(config.checkpointing),
            device=device,
            dtype=dtype,
        )

        if config.bc_initial_model is not None:
            from kanachan.training.core.dataset_fingerprint import sha256_file_bytes

            _, bc_model_sha256 = sha256_file_bytes(Path(config.bc_initial_model))
            if rank == 0:
                logging.info("bc_model_sha256=%s", bc_model_sha256)
            teacher = load_model(Path(config.bc_initial_model), map_location="cpu")
            bodies = [m for m in teacher.modules() if type(m) is StructuredDualDecoder]
            heads = [m for m in teacher.modules() if type(m) is StructuredActionHead]
            if len(bodies) != 1 or len(heads) != 1:
                raise ValueError(
                    f"bc_initial_model {config.bc_initial_model} does not contain a unique StructuredDualDecoder + StructuredActionHead."
                )
            module.init_from_bc(
                bodies[0],
                heads[0],
                keep_bc_anchor=bool(config.keep_bc_anchor or config.kl_coef > 0.0),
            )
            module.configure_freeze(
                freeze_decoder1=bool(config.freeze_decoder1),
                freeze_shared_tile_emb=config.freeze_shared_tile_emb,
                final_rank_weight=float(config.final_rank_weight),
            )

        preloaded_resume_holder: list[dict[str, Any]] | None = None
        if config.resume_from is not None and module.bc_anchor_backbone is not None:
            from kanachan.training.iql.joint_v2 import (
                peek_joint_iql_checkpoint_anchor_reward_weights,
            )

            def _preload_and_apply_anchor() -> dict[str, Any]:
                payload_local = torch.load(
                    Path(config.resume_from), map_location="cpu", weights_only=True
                )
                saved_anchor_rw = peek_joint_iql_checkpoint_anchor_reward_weights(
                    payload_local
                )
                if saved_anchor_rw is not None:
                    assert module.bc_anchor_backbone is not None
                    if config.bc_initial_model is not None:
                        if module.bc_anchor_backbone.reward_weights != saved_anchor_rw:
                            raise ValueError(
                                f"bc_initial_model reward_weights={module.bc_anchor_backbone.reward_weights} "
                                f"disagrees with resume checkpoint bc_anchor_reward_weights={saved_anchor_rw} (Fail-Closed)."
                            )
                    else:
                        module.bc_anchor_backbone.reward_weights = saved_anchor_rw
                return payload_local

            preloaded_payload = ddp_sync_local_call(
                _preload_and_apply_anchor,
                is_ddp=(world_size >= 2),
                phase="iql_preload_resume_checkpoint",
            )
            preloaded_resume_holder = [preloaded_payload]
            del preloaded_payload

        # Freeze zero-rate parameters before DDP captures its reducer buckets.
        optimizer = build_joint_iql_optimizer(
            module,
            base_lr=float(config.optimizer.learning_rate),
            weight_decay=float(config.optimizer.weight_decay),
            eps=float(config.optimizer.epsilon),
            decoder1_lr_scale=float(config.decoder1_lr_scale),
            shared_tile_emb_lr_scale=getattr(config, "shared_tile_emb_lr_scale", None),
            critic_lr_scale=critic_lr_scale,
            device=device,
        )

        if world_size >= 2:
            module.to(device=device)
            for p in module.parameters():
                broadcast(p.data, src=0)
            for b in module.buffers():
                broadcast(b.data, src=0)
            if device.type == "cuda":
                ddp_wrapped: DistributedDataParallel | None = DistributedDataParallel(
                    module,
                    device_ids=[local_rank],
                    output_device=local_rank,
                    broadcast_buffers=False,
                )
            else:
                ddp_wrapped = DistributedDataParallel(module, broadcast_buffers=False)
        else:
            ddp_wrapped = None

        validate_optimizer_parameter_coverage(
            module,
            optimizer,
            inactive_param_ids=expected_inactive_iql_param_ids(module),
            context="run_joint_v2_iql",
        )
        scheduler = _build_optional_scheduler(optimizer, config.optimizer)
        scaler = GradScaler(
            "cuda",
            enabled=(device.type == "cuda" and amp_dtype == torch.float16),
        )
        training_cfg = {
            "reward_scheme": reward_scheme,
            "score_unit": float(config.score_unit),
            "round_weight": float(config.round_weight),
            "reservoir_size": int(dataset.reservoir_size),
            "warmup_transitions": int(dataset.warmup_transitions),
            "prefill_full_pass": bool(dataset.prefill_full_pass),
            "batch_size": int(config.batch_size),
            "gradient_accumulation_steps": int(config.gradient_accumulation_steps),
            "q_max_gradient_norm": float(config.q_max_gradient_norm),
            "suit_augmentation": bool(config.suit_augmentation),
            "aug_seed": int(config.aug_seed),
            "sampler_seed": int(config.sampler_seed),
            "drop_last": bool(config.drop_last),
            "max_games": int(config.max_games) if config.max_games is not None else None,
            "max_batches": int(config.max_batches) if config.max_batches is not None else None,
            "prefetch_batches": int(config.prefetch_batches),
            "dtype": str(dtype),
            "amp_dtype": str(amp_dtype),
            "world_size": int(world_size),
            "optimizer_type": str(config.optimizer.type),
            "epsilon": float(config.optimizer.epsilon),
            "warmup_steps": int(getattr(config.optimizer, "warmup_steps", 0)),
            "annealing_schedule": str(getattr(config.optimizer, "annealing_schedule", "cosine")),
            "min_lr_ratio": float(getattr(config.optimizer, "min_lr_ratio", 0.05)),
            "annealing_steps": int(getattr(config.optimizer, "annealing_steps", 0)),
            "annealing_steps_factor": int(getattr(config.optimizer, "annealing_steps_factor", 1)),
            "warmup_start_lr": float(getattr(config.optimizer, "warmup_start_lr", 0.0)),
        }
        if dataset.sampling_mode != "reservoir":
            training_cfg["sampling_mode"] = dataset.sampling_mode
        resolved_grp = dataset.grp if dataset.grp is not None else frozen_grp
        recipe = build_joint_iql_recipe(
            module,
            base_lr=float(config.optimizer.learning_rate),
            weight_decay=float(config.optimizer.weight_decay),
            decoder1_lr_scale=float(config.decoder1_lr_scale),
            shared_tile_emb_lr_scale=getattr(config, "shared_tile_emb_lr_scale", None),
            critic_lr_scale=critic_lr_scale,
            grp=resolved_grp,
            data_sha256=dataset.data_sha256,
            source_data_sha256=dataset.source_data_sha256,
            preprocess_recipe_sha256=dataset.preprocess_recipe_sha256,
            training_config=training_cfg,
        )

        arch_meta = {
            "training_mode": "v2_joint",
            "architecture": recipe["architecture"],
            "preset": recipe["backbone"]["preset"],
            "reward_scheme": reward_scheme,
            "grp_sha256": recipe["grp_sha256"],
            "use_cql_quantile_head": recipe["iql"]["use_cql_quantile_head"],
            "final_rank_weight": recipe["iql"]["final_rank_weight"],
            "sampling_mode": dataset.sampling_mode,
            "zero_init_critics": zero_init_critics,
            "mc_value_weight": mc_value_weight,
            "awr_inv_temp_beta": float(config.awr_inv_temp_beta),
            "awr_warmup_steps": awr_warmup_steps,
            "critic_lr_scale": critic_lr_scale,
            "target_ema_tau": float(config.target_update_rate),
            "qr_loss_weight": qr_loss_weight,
            "kl_coef": recipe["iql"]["kl_coef"],
            "data_sha256": recipe["data_sha256"],
            "source_data_sha256": dataset.source_data_sha256,
            "preprocess_recipe_sha256": dataset.preprocess_recipe_sha256,
            "training_config": training_cfg,
            "world_size": world_size,
        }
        if rank == 0:
            logging.info("Model type: implicit Q-learning V2 joint (v2_joint)")
            if dataset.prefill_full_pass:
                logging.warning(
                    "prefill_full_pass=True selects legacy reservoir sampling. "
                    "First-pass training is limited to the buffer size. "
                    "For full coverage use sampling_mode=shuffle prefill_full_pass=false."
                )
            logging.info(
                "Sampling mode=%s, buffer=%d, prefill_full_pass=%s",
                dataset.sampling_mode, dataset.reservoir_size, dataset.prefill_full_pass,
            )
            logging.info(
                "Architecture: %s (preset=%s, reward=%s, beta=%g, critic_lr_scale=%g, ema_tau=%g)",
                arch_meta["architecture"],
                arch_meta["preset"],
                reward_scheme,
                float(config.awr_inv_temp_beta),
                critic_lr_scale,
                float(config.target_update_rate),
            )
            _config.device.dump(
                world_size=world_size,
                rank=rank,
                local_rank=local_rank,
                device=device,
                dtype=dtype,
                amp_dtype=amp_dtype,
            )
            _config.encoder.dump(config.encoder)
            _config.optimizer.dump(config.optimizer)
            if resolved_grp is not None:
                logging.info("FrozenGRP checksum: %s (report=%s)", resolved_grp.grp_sha256, resolved_grp.calibration_report)

        tensorboard_path = output_prefix / "tensorboard"
        summary_writer: SummaryWriter | None = None
        if rank == 0:
            try:
                tensorboard_path.mkdir(parents=True, exist_ok=True)
                summary_writer = SummaryWriter(log_dir=tensorboard_path)
            except Exception as exc:  # noqa: BLE001
                logging.warning(
                    "iql_v2: Disabling Rank-0 TensorBoard after initialization failure at %s: %s",
                    tensorboard_path,
                    exc,
                )
                summary_writer = None
        try:
            if rank == 0 and summary_writer is not None:
                try:
                    summary_writer.add_text("architecture/summary", json.dumps(arch_meta, sort_keys=True), 0)
                except Exception as exc:  # noqa: BLE001
                    logging.warning("iql_v2: Failed to write architecture summary to TensorBoard: %s", exc)
            result = train_joint_iql_batches(
                module,
                dataset,
                optimizer,
                recipe=recipe,
                device=device,
                amp_dtype=amp_dtype,
                max_grad_norm=float(config.q_max_gradient_norm),
                scheduler=scheduler,
                grad_scaler=scaler,
                ckpt_dir=ckpt_dir,
                checkpoint_every=int(config.snapshot_interval),
                resume_from=config.resume_from,
                preloaded_resume_payload=preloaded_resume_holder,
                ddp_wrapped=ddp_wrapped,
                log_interval=int(getattr(config, "log_interval", 50)),
                verify_initial_anchor=(
                    config.bc_initial_model is not None and config.resume_from is None
                    and module.bc_anchor_backbone is not None
                ),
                max_steps=config.max_steps,
                grad_accum_steps=int(config.gradient_accumulation_steps),
                max_nonfinite_steps=(
                    int(max_nonfinite_steps) if max_nonfinite_steps is not None else None
                ),
                max_consecutive_nonfinite_steps=(
                    int(max_consecutive_nonfinite_steps)
                    if max_consecutive_nonfinite_steps is not None
                    else None
                ),
                require_optimizer_progress=require_optimizer_progress,
                summary_writer=(summary_writer if rank == 0 else None),
                log_prefix="iql_v2",
            )
            if rank == 0 and summary_writer is not None:
                try:
                    if int(result.get("last_flushed_step", -1)) != int(result["step"]):
                        for k, v in result.get("metrics", {}).items():
                            if math.isfinite(float(v)):
                                summary_writer.add_scalar(f"iql_v2/{k}", float(v), int(result["step"]))
                    summary_writer.flush()
                except Exception as exc:  # noqa: BLE001
                    logging.warning("iql_v2: Failed to flush final TensorBoard metrics: %s", exc)
        finally:
            if summary_writer is not None:
                try:
                    summary_writer.close()
                except Exception as exc:  # noqa: BLE001
                    logging.warning("iql_v2: Failed to close TensorBoard writer cleanly: %s", exc)
        preloaded_resume_holder = None

        final_step = int(result["step"])
        if require_optimizer_progress and int(result["optimizer_steps"]) <= 0:
            raise RuntimeError(
                "Refusing to save final Joint IQL checkpoint/Actor with zero cumulative optimizer updates "
                f"(step={final_step}, skipped_steps={result['skipped_steps']})."
            )
        need_final = result.get("last_saved_ckpt_step") != final_step
        if need_final:
            cur_stream_state = None
            stream_state_exc: BaseException | None = None
            try:
                cur_stream_state = dataset.state_dict()
            except BaseException as exc:  # noqa: BLE001
                stream_state_exc = exc
            if world_size >= 2:
                sync_dev = (
                    torch.device("cpu")
                    if torch.distributed.get_backend() == "gloo"
                    else device
                )
                st_flag = torch.tensor(
                    [1 if stream_state_exc is not None else 0],
                    device=sync_dev,
                    dtype=torch.int32,
                )
                torch.distributed.all_reduce(
                    st_flag, op=torch.distributed.ReduceOp.MAX
                )
                if int(st_flag.item()) > 0:
                    if stream_state_exc is not None:
                        raise stream_state_exc
                    raise RuntimeError(
                        "Peer rank failed while snapshotting streaming dataset state before final checkpoint."
                    )
            elif stream_state_exc is not None:
                raise stream_state_exc
            save_joint_iql_checkpoint(
                ckpt_dir,
                module,
                optimizer,
                step=final_step,
                cursor=int(result["cursor"]),
                recipe=recipe,
                scheduler=scheduler,
                grad_scaler=scaler,
                numerical_stats={
                    "anchor_pending": int(result.get("anchor_pending", False)),
                    "optimizer_steps": int(result["optimizer_steps"]),
                    "skipped_steps": int(result["skipped_steps"]),
                    "nonfinite_loss_steps": int(result["nonfinite_loss_steps"]),
                    "nonfinite_grad_steps": int(result["nonfinite_grad_steps"]),
                    "consecutive_nonfinite_steps": int(
                        result.get("consecutive_nonfinite_steps", 0)
                    ),
                    "peak_consecutive_nonfinite_steps": int(
                        result.get("peak_consecutive_nonfinite_steps", 0)
                    ),
                },
                stream_state=cur_stream_state,
            )
        dump_err: list[str | None] = [None]
        if rank == 0:
            try:
                module.dump_actor(ckpt_dir / "model.kanachan")
            except BaseException as exc:  # noqa: BLE001
                dump_err[0] = f"{type(exc).__name__}: {exc}"
        if world_size >= 2:
            torch.distributed.broadcast_object_list(dump_err, src=0)
        if dump_err[0] is not None:
            raise RuntimeError(f"Rank-0 Joint IQL actor export failed: {dump_err[0]}")
        return result
    finally:
        if dataset is not None:
            dataset.close()
        if initialized_pg and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
from kanachan.nn import TwinQActor
from kanachan.nn.decision_factory import (
    make_backbone, make_candidate_head, make_state_head, candidate_head_keys,
    network_description,
)
from kanachan.nn.decision_value import transfer_bc_features
from kanachan.training.core import decision_checkpoint
from kanachan.training.core.final_rank import final_rank_loss
from kanachan.nn.functional import compute_td_target, expectile_loss
from kanachan.model_loader import dump_object, load_model
import kanachan.training.core.config as _config


def _training(
    *,
    training_data: Path,
    contiguous_training_data: bool,
    rewrite_rooms: int | None,
    rewrite_grades: int | None,
    replay_buffer_size: int,
    num_workers: int,
    device: torch.device,
    dtype: torch.dtype,
    amp_dtype: torch.dtype,
    value_network: nn.Module,
    q1_source_network: nn.Module,
    q2_source_network: nn.Module,
    q1_target_network: nn.Module,
    q2_target_network: nn.Module,
    reward_plugin: Path,
    discount_factor: float,
    expectile: float,
    batch_size: int,
    gradient_accumulation_steps: int,
    v_max_gradient_norm: float,
    q_max_gradient_norm: float,
    value_optimizer: Optimizer,
    q1_optimizer: Optimizer,
    q2_optimizer: Optimizer,
    value_lr_scheduler: LRScheduler | None,
    q1_lr_scheduler: LRScheduler | None,
    q2_lr_scheduler: LRScheduler | None,
    target_update_interval: int,
    target_update_rate: float,
    snapshot_interval: int,
    num_samples: int,
    summary_writer: SummaryWriter | None,
    snapshot_writer: SnapshotWriter,
    initial_optimizer_steps: int = 0,
    initial_grad_scaler_state: dict | None = None,
    initial_rng_state: dict | None = None,
    final_rank_weight: float = 0.0,
) -> None:
    start_time = datetime.datetime.now()

    move_optimizer_state(value_optimizer)
    move_optimizer_state(q1_optimizer)
    move_optimizer_state(q2_optimizer)

    world_size, rank, local_rank = get_distributed_environment()

    is_amp_enabled = device.type == "cuda" and dtype != amp_dtype

    # Load the reward plugin.
    with open(reward_plugin, encoding="UTF-8") as file_pointer:
        exec(file_pointer.read(), globals())  # pylint: disable=exec-used

    if replay_buffer_size >= 1:
        data_loader = EpisodeReplayBuffer(
            training_data=training_data,
            contiguous_training_data=contiguous_training_data,
            num_skip_samples=num_samples,
            rewrite_rooms=rewrite_rooms,
            rewrite_grades=rewrite_grades,
            # pylint: disable=undefined-variable
            get_reward=get_reward,  # type: ignore # noqa: F821
            discount_factor=discount_factor,
            dtype=dtype,
            max_size=replay_buffer_size,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=(num_workers >= 1),
        )
    else:
        data_loader = DataLoader(
            path=training_data,
            num_skip_samples=num_samples,
            rewrite_rooms=rewrite_rooms,
            rewrite_grades=rewrite_grades,
            # pylint: disable=undefined-variable
            get_reward=get_reward,  # type: ignore # noqa: F821
            dtype=dtype,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=(num_workers >= 1),
            drop_last=(world_size >= 2),
        )

    last_snapshot: int | None = None
    if snapshot_interval > 0:
        last_snapshot = num_samples

    is_amp_enabled = device.type == "cuda" and dtype != amp_dtype
    autocast_kwargs: dict[str, Any] = {
        "device_type": device.type,
        "dtype": amp_dtype,
        "enabled": is_amp_enabled,
        # Reusing a source model under no_grad can cache detached AMP weights.
        "cache_enabled": False,
    }
    grad_scaler = GradScaler(
        "cuda", enabled=(is_amp_enabled and amp_dtype == torch.float16)
    )
    if initial_grad_scaler_state is not None and grad_scaler.is_enabled():
        grad_scaler.load_state_dict(initial_grad_scaler_state)

    batch_count = 0
    pending_samples = 0
    epoch_start_samples = num_samples
    configured_batch_size = batch_size
    progress = TrainingProgress(
        summary_writer,
        batch_size,
        gradient_accumulation_steps,
        target_update_interval,
        target_update_rate,
        initial_optimizer_steps=initial_optimizer_steps,
    )

    decision_checkpoint.restore(initial_rng_state)
    for data, is_last in with_last(data_loader):
        data = data.to(device=device)
        assert isinstance(data, TensorDict)

        local_batch_size: int = data.size(0)  # type: ignore

        action = data["action"]
        assert action.device == device
        assert action.dtype == torch.int32
        assert action.dim() == 1
        assert action.size(0) == data.size(0)

        done = data["next", "done"]
        assert done.device == device
        assert done.dtype == torch.bool
        assert done.dim() == 1
        assert done.size(0) == data.size(0)

        def _compute_q_target(
            q_target_model: nn.Module,
        ) -> tuple[torch.Tensor, float]:
            copy = TensorDict(
                {
                    "sparse": data["sparse"].detach().clone(),
                    "numeric": data["numeric"].detach().clone(),
                    "progression": data["progression"].detach().clone(),
                    "candidates": data["candidates"].detach().clone(),
                },
                batch_size=data.size(0),
                device=device,
            )
            with torch.autocast(**autocast_kwargs):
                q_target_model(copy)
            q = copy["action_value"]
            assert q.dim() == 2
            assert q.size(0) == data.size(0)
            assert q.size(1) == MAX_NUM_ACTION_CANDIDATES
            q = q[torch.arange(local_batch_size, device=device), action.long()]
            assert q.dim() == 1
            assert q.size(0) == data.size(0)

            q_batch_mean = q.detach().clone().mean()
            if world_size >= 2:
                average_tensor(q_batch_mean)

            return q, q_batch_mean.item()

        # Get the Q target value to compute the loss of the V model.
        with torch.no_grad():
            q1, q1_mean = _compute_q_target(q1_target_network)
            q2, q2_mean = _compute_q_target(q2_target_network)

            q = torch.minimum(q1, q2)
            q = q.detach().clone()
            assert q.dim() == 1
            assert q.size(0) == data.size(0)

        # Backprop for the V model.
        copy = TensorDict(
            {
                "sparse": data["sparse"].detach().clone(),
                "numeric": data["numeric"].detach().clone(),
                "progression": data["progression"].detach().clone(),
                "candidates": data["candidates"].detach().clone(),
            },
            batch_size=data.size(0),
            device=device,
        )
        with torch.autocast(**autocast_kwargs):
            value_network(copy)
        value = copy["state_value"]
        assert value.dim() == 1
        assert value.size(0) == data.size(0)

        value_mean = value.detach().clone().mean()
        if world_size >= 2:
            average_tensor(value_mean)

        value_loss = expectile_loss(q, value, expectile)
        final_rank_metrics: tuple[float, float] | None = None
        if final_rank_weight > 0:
            auxiliary_loss = final_rank_loss(copy["final_rank_logits"], data)
            value_loss = value_loss + final_rank_weight * auxiliary_loss
            if rank == 0:
                final_rank_metrics = (
                    float(auxiliary_loss.item()),
                    float(data["next", "end_of_game"].sum().item()),
                )

        _value_loss = value_loss.detach().clone()
        if world_size >= 2:
            average_tensor(_value_loss)
        value_loss_to_display = _value_loss.item()
        if not math.isfinite(value_loss_to_display):
            raise RuntimeError("Value loss becomes non-finite.")

        value_loss *= local_batch_size / (configured_batch_size * gradient_accumulation_steps)
        grad_scaler.scale(value_loss).backward()

        # Get the reward to compute the loss of the Q source models.
        reward = data["next", "reward"]

        # Get V to compute the loss of the Q source models.
        # A terminal observation in the RL format is entirely padding. Never
        # feed it to the decision decoder (even if the resulting V is masked).
        discount = data.get(("next", "discount"), discount_factor)
        discount_tensor = torch.as_tensor(discount, device=device)
        bootstrap = ~done & (discount_tensor != 0)
        copy = TensorDict(
            {
                key: data["next", key][bootstrap].detach().clone()
                for key in ("sparse", "numeric", "progression", "candidates")
            },
            batch_size=int(bootstrap.sum().item()),
            device=device,
        )
        with torch.no_grad(), torch.autocast(**autocast_kwargs):
            value = torch.zeros_like(reward)
            if copy.size(0) > 0:
                # No-gradient evaluation must bypass DDP: ranks may have
                # different numbers of nonterminal samples, including zero.
                value_evaluator = (
                    value_network.module
                    if isinstance(value_network, DistributedDataParallel) else value_network
                )
                value_evaluator(copy)
                value = value.to(copy["state_value"].dtype)
                value[bootstrap] = copy["state_value"]
            target = compute_td_target(
                reward, value, done, discount
            )

        def _backprop(q_source_network: nn.Module) -> float:
            copy = TensorDict(
                {
                    "sparse": data["sparse"].detach().clone(),
                    "numeric": data["numeric"].detach().clone(),
                    "progression": data["progression"].detach().clone(),
                    "candidates": data["candidates"].detach().clone(),
                },
                batch_size=data.size(0),
                device=device,
            )
            with torch.autocast(**autocast_kwargs):
                q_source_network(copy)
            q = copy["action_value"]
            assert q.dim() == 2
            assert q.size(0) == data.size(0)
            assert q.size(1) == MAX_NUM_ACTION_CANDIDATES
            q = q[torch.arange(local_batch_size, device=device), action.long()]

            loss_dtype = torch.float64 if dtype == torch.float64 else torch.float32
            q_loss = target.to(loss_dtype) - q.to(loss_dtype)
            q_loss = q_loss**2.0
            q_loss = torch.mean(q_loss)

            _q_loss = q_loss.detach().clone()
            if world_size >= 2:
                average_tensor(_q_loss)
            q_loss_to_display = _q_loss.item()
            if not math.isfinite(q_loss_to_display):
                raise RuntimeError("Q loss becomes non-finite.")

            q_loss *= local_batch_size / (configured_batch_size * gradient_accumulation_steps)
            grad_scaler.scale(q_loss).backward()

            return q_loss_to_display

        # Backprop for the Q1 source network.
        q1_loss_to_display = _backprop(q1_source_network)

        # Backprop for the Q2 source network.
        q2_loss_to_display = _backprop(q2_source_network)

        num_samples += local_batch_size * world_size
        pending_samples += local_batch_size * world_size
        batch_count += 1

        def _step(
            network: nn.Module,
            max_gradient_norm: float,
            optimizer: Optimizer,
            scheduler,
        ) -> float:
            gradient = get_gradient(network)
            # pylint: disable=not-callable
            gradient_norm = float(torch.linalg.vector_norm(gradient).item())
            nn.utils.clip_grad_norm_(
                network.parameters(),
                max_gradient_norm,
                error_if_nonfinite=True,
            )
            grad_scaler.step(optimizer)
            if scheduler is not None:
                scheduler.step()

            return gradient_norm

        if batch_count % gradient_accumulation_steps == 0 or is_last:
            normalization = (
                configured_batch_size * world_size * gradient_accumulation_steps
                / pending_samples
            )
            rescale_gradients(value_network, normalization)
            rescale_gradients(q1_source_network, normalization)
            rescale_gradients(q2_source_network, normalization)
            pending_samples = 0
            grad_scaler.unscale_(value_optimizer)
            grad_scaler.unscale_(q1_optimizer)
            grad_scaler.unscale_(q2_optimizer)
            is_grad_nonfinite = (
                is_gradient_nonfinite(value_network)
                | is_gradient_nonfinite(q1_source_network)
                | is_gradient_nonfinite(q2_source_network)
            ).to(dtype=torch.int32)
            if world_size >= 2:
                all_reduce(is_grad_nonfinite)
            if is_grad_nonfinite.item() >= 1:
                logging.warning(
                    "Skip an optimization step because of non-finite "
                    "values in the gradient."
                )
                backoff_gradient_scale(grad_scaler)
                value_optimizer.zero_grad()
                q1_optimizer.zero_grad()
                q2_optimizer.zero_grad()
                continue

            def _compute_and_clip(
                network: nn.Module,
                max_gradient_norm: float,
            ) -> float:
                gradient = get_gradient(network)
                # pylint: disable=not-callable
                gradient_norm = float(torch.linalg.vector_norm(gradient).item())
                if not math.isfinite(gradient_norm):
                    return gradient_norm
                nn.utils.clip_grad_norm_(
                    network.parameters(),
                    max_gradient_norm,
                    error_if_nonfinite=True,
                )
                return gradient_norm

            v_gradient_norm = _compute_and_clip(value_network, v_max_gradient_norm)
            q1_gradient_norm = _compute_and_clip(q1_source_network, q_max_gradient_norm)
            q2_gradient_norm = _compute_and_clip(q2_source_network, q_max_gradient_norm)
            is_norm_nonfinite = torch.tensor(
                int(
                    not (
                        math.isfinite(v_gradient_norm)
                        and math.isfinite(q1_gradient_norm)
                        and math.isfinite(q2_gradient_norm)
                    )
                ),
                device=device,
                dtype=torch.int32,
            )
            if world_size >= 2:
                all_reduce(is_norm_nonfinite)
            if int(is_norm_nonfinite.item()) >= 1:
                logging.warning(
                    "Skip an optimization step because of non-finite gradient norm."
                )
                backoff_gradient_scale(grad_scaler)
                value_optimizer.zero_grad()
                q1_optimizer.zero_grad()
                q2_optimizer.zero_grad()
                continue

            grad_scaler.step(value_optimizer)
            grad_scaler.step(q1_optimizer)
            grad_scaler.step(q2_optimizer)
            old_scale = grad_scaler.get_scale() if grad_scaler.is_enabled() else None
            grad_scaler.update()
            step_skipped = old_scale is not None and grad_scaler.get_scale() < old_scale
            if not step_skipped:
                if value_lr_scheduler is not None:
                    value_lr_scheduler.step()
                if q1_lr_scheduler is not None:
                    q1_lr_scheduler.step()
                if q2_lr_scheduler is not None:
                    q2_lr_scheduler.step()
                progress.optimizer_step(num_samples)

            value_optimizer.zero_grad()
            q1_optimizer.zero_grad()
            q2_optimizer.zero_grad()

            if not step_skipped and progress.total_optimizer_steps % target_update_interval == 0:
                with torch.no_grad():
                    for _param, _target_param in zip(
                        q1_source_network.parameters(),
                        q1_target_network.parameters(),
                    ):
                        _target_param.mul_(1.0 - target_update_rate).add_(
                            _param, alpha=target_update_rate
                        )
                    for _param, _target_param in zip(
                        q2_source_network.parameters(),
                        q2_target_network.parameters(),
                    ):
                        _target_param.mul_(1.0 - target_update_rate).add_(
                            _param, alpha=target_update_rate
                        )

                progress.target_update(num_samples)

            if rank == 0:
                logging.info(
                    "sample = %d, V loss = %E, Q1 loss = %E, Q2 loss = %E, "
                    "V gradient norm = %E, Q1 gradient norm = %E, "
                    "Q2 gradient norm = %E",
                    num_samples,
                    value_loss_to_display,
                    q1_loss_to_display,
                    q2_loss_to_display,
                    v_gradient_norm,
                    q1_gradient_norm,
                    q2_gradient_norm,
                )
                if summary_writer is not None:
                    summary_writer.add_scalars(
                        "Q", {"Q1": q1_mean, "Q2": q2_mean}, num_samples
                    )
                    summary_writer.add_scalars(
                        "Q Gradient Norm",
                        {"Q1": q1_gradient_norm, "Q2": q2_gradient_norm},
                        num_samples,
                    )
                    summary_writer.add_scalars(
                        "Q Loss",
                        {"Q1": q1_loss_to_display, "Q2": q2_loss_to_display},
                        num_samples,
                    )
                    summary_writer.add_scalar(
                        "Value", value_mean.item(), num_samples
                    )
                    summary_writer.add_scalar(
                        "Value Gradient Norm", v_gradient_norm, num_samples
                    )
                    summary_writer.add_scalar(
                        "Value Loss", value_loss_to_display, num_samples
                    )
                    if final_rank_metrics is not None:
                        summary_writer.add_scalar(
                            "Final Rank Loss", final_rank_metrics[0], num_samples
                        )
                        summary_writer.add_scalar(
                            "Final Rank Labeled Samples", final_rank_metrics[1], num_samples
                        )
        else:
            if rank == 0:
                logging.info(
                    "sample = %d, value loss = %E, Q1 loss = %E, Q2 loss = %E",
                    num_samples,
                    value_loss_to_display,
                    q1_loss_to_display,
                    q2_loss_to_display,
                )
                if summary_writer is not None:
                    summary_writer.add_scalars(
                        "Q", {"Q1": q1_mean, "Q2": q2_mean}, num_samples
                    )
                    summary_writer.add_scalars(
                        "Q Loss",
                        {"Q1": q1_loss_to_display, "Q2": q2_loss_to_display},
                        num_samples,
                    )
                    summary_writer.add_scalar(
                        "Value", value_mean.item(), num_samples
                    )
                    summary_writer.add_scalar(
                        "Value Loss", value_loss_to_display, num_samples
                    )
                    if final_rank_metrics is not None:
                        summary_writer.add_scalar(
                            "Final Rank Loss", final_rank_metrics[0], num_samples
                        )
                        summary_writer.add_scalar(
                            "Final Rank Labeled Samples", final_rank_metrics[1], num_samples
                        )

        if (
            last_snapshot is not None
            and num_samples - last_snapshot >= snapshot_interval
            and pending_samples == 0
            and (
                num_workers <= 1
                or (num_samples - epoch_start_samples)
                % (configured_batch_size * world_size * num_workers)
                == 0
            )
        ):
            consolidate_optimizer_state(value_optimizer, q1_optimizer, q2_optimizer)
            if rank == 0:
                snapshot_writer(
                    num_samples, optimizer_steps=progress.total_optimizer_steps,
                    grad_scaler_state=grad_scaler.state_dict() if grad_scaler.is_enabled() else None,
                )
            last_snapshot = num_samples

    progress.finish(0)
    elapsed_time = datetime.datetime.now() - start_time
    consolidate_optimizer_state(value_optimizer, q1_optimizer, q2_optimizer)

    if rank == 0:
        logging.info(
            "A training has finished (elapsed time = %s).", elapsed_time
        )
        snapshot_writer(
            None,
            resume_num_samples=num_samples - pending_samples,
            optimizer_steps=progress.total_optimizer_steps,
            cursor_is_exact=(num_workers <= 1 or pending_samples == 0),
            grad_scaler_state=grad_scaler.state_dict() if grad_scaler.is_enabled() else None,
        )


@hydra.main(version_base=None, config_name="config")
def _main(config: DictConfig) -> None:
    (
        world_size,
        rank,
        local_rank,
        device,
        dtype,
        amp_dtype,
    ) = _config.device.validate(config)

    training_mode = str(getattr(config, "training_mode", "legacy_five_net"))
    if training_mode not in ("legacy_five_net", "v2_joint"):
        raise ValueError(
            f"Unknown IQL training_mode={training_mode!r}; expected 'legacy_five_net' or 'v2_joint'."
        )

    if not config.training_data.exists():
        errmsg = f"{config.training_data}: Does not exist."
        raise RuntimeError(errmsg)
    if training_mode == "legacy_five_net" and not config.training_data.is_file():
        errmsg = f"{config.training_data}: Not a file."
        raise RuntimeError(errmsg)

    room_map = {"bronze": 0, "silver": 1, "gold": 2, "jade": 3, "throne": 4}
    grade_map = {
        "novice1": 0, "novice2": 1, "novice3": 2,
        "adept1": 3, "adept2": 4, "adept3": 5,
        "expert1": 6, "expert2": 7, "expert3": 8,
        "master1": 9, "master2": 10, "master3": 11,
        "saint1": 12, "saint2": 13, "saint3": 14, "celestial": 15,
    }
    config.rewrite_rooms = _normalize_rewrite_arg(
        config.rewrite_rooms, room_map, upper=4, name="rewrite_rooms"
    )
    config.rewrite_grades = _normalize_rewrite_arg(
        config.rewrite_grades, grade_map, upper=15, name="rewrite_grades"
    )

    if config.num_workers is None and training_mode != "v2_joint":
        config.num_workers = 0 if device.type == "cpu" else 2
    if config.num_workers is not None and int(config.num_workers) < 0:
        raise RuntimeError("num_workers must be a non-negative integer.")

    if config.replay_buffer_size < 0:
        errmsg = (
            f"{config.replay_buffer_size}: `replay_buffer_size` must be"
            " a non-negative integer."
        )
        raise RuntimeError(errmsg)
    if training_mode == "legacy_five_net" and config.contiguous_training_data and config.replay_buffer_size == 0:
        errmsg = "Use `replay_buffer_size` for `contiguous_training_data`."
        raise RuntimeError(errmsg)

    _config.encoder.validate(config.encoder)

    # Fail-closed guard: never silently route Structured V2 architecture through legacy 5-network IQL.
    if config.encoder.architecture == "structured_dual_v2" and training_mode != "v2_joint":
        raise ValueError(
            "Structured V2 encoder architecture ('structured_dual_v2') cannot run on the legacy "
            "five-network IQL baseline; use --config-name v2_joint or training_mode=v2_joint."
        )

    if training_mode == "v2_joint":
        run_joint_v2_iql(
            config,
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            device=device,
            dtype=dtype,
            amp_dtype=amp_dtype,
        )
        return

    _config.decoder.validate(config.decoder, config.encoder.dimension)

    if config.initial_model_prefix is not None and config.decoder.load_from is not None:
        raise RuntimeError("initial_model_prefix conflicts with decoder.load_from.")

    if config.decoder.load_from is not None:
        raise RuntimeError(
            "decoder.load_from is not supported for separate Q/V heads. "
            "Use encoder.load_from for BC features, then initialize the AWR "
            "policy with the BC encoder and decoder when extracting a policy."
        )

    if config.bc_initial_model is not None:
        if config.encoder.architecture not in ("dense_decoder", "structured_dual_v2"):
            raise ValueError("bc_initial_model requires dense_decoder or structured_dual_v2.")
        if config.initial_model_prefix is not None or config.encoder.load_from is not None:
            raise ValueError("bc_initial_model conflicts with resume or encoder.load_from.")
        if not config.bc_initial_model.is_file():
            raise ValueError("bc_initial_model must be an existing model file.")
    if not math.isfinite(config.final_rank_weight) or config.final_rank_weight < 0:
        raise ValueError("final_rank_weight must be finite and nonnegative.")
    if config.final_rank_weight > 0 and config.encoder.architecture not in ("dense_decoder", "structured_dual_v2"):
        raise ValueError("The final-rank auxiliary head requires dense_decoder or structured_dual_v2.")
    if not config.double_q_learning:
        raise ValueError("IQL requires two critics; double_q_learning=false is not supported.")

    if config.initial_model_prefix is not None:
        if config.encoder.load_from is not None:
            errmsg = (
                "`initial_model_prefix` conflicts with `encoder.load_from`."
            )
            raise RuntimeError(errmsg)
        if not config.initial_model_prefix.exists():
            errmsg = f"{config.initial_model_prefix}: Does not exist."
            raise RuntimeError(errmsg)
        if not config.initial_model_prefix.is_dir():
            errmsg = f"{config.initial_model_prefix}: Not a directory."
            raise RuntimeError(errmsg)

    if config.initial_model_index is not None:
        if config.initial_model_prefix is None:
            errmsg = (
                "`initial_model_index` must be combined with"
                " `initial_model_prefix`."
            )
            raise RuntimeError(errmsg)
        if config.initial_model_index < 0:
            errmsg = (
                f"{config.initial_model_index}: An invalid initial model"
                " index."
            )
            raise RuntimeError(errmsg)

    num_samples = 0
    initial_optimizer_steps = 0
    initial_grad_scaler_state = None
    value_encoder_snapshot_path: Path | None = None
    value_decoder_snapshot_path: Path | None = None
    q1_source_encoder_snapshot_path: Path | None = None
    q1_source_decoder_snapshot_path: Path | None = None
    q2_source_encoder_snapshot_path: Path | None = None
    q2_source_decoder_snapshot_path: Path | None = None
    q1_target_encoder_snapshot_path: Path | None = None
    q1_target_decoder_snapshot_path: Path | None = None
    q2_target_encoder_snapshot_path: Path | None = None
    q2_target_decoder_snapshot_path: Path | None = None
    value_optimizer_snapshot_path: Path | None = None
    q1_optimizer_snapshot_path: Path | None = None
    q2_optimizer_snapshot_path: Path | None = None
    value_lr_scheduler_snapshot_path: Path | None = None
    q1_lr_scheduler_snapshot_path: Path | None = None
    q2_lr_scheduler_snapshot_path: Path | None = None

    if config.initial_model_prefix is not None:
        assert config.encoder.load_from is None

        if config.initial_model_index is None:
            for child in os.listdir(config.initial_model_prefix):
                match = re.search(
                    "^(?:(?:(?:value|q[12]-source|q[12]-target)-(?:encoder|decoder))|value-optimizer|q[12]-optimizer|value-lr-scheduler|q[12]-lr-scheduler)(?:\\.(\\d+))?\\.pth$",
                    child,
                )
                if match is None:
                    continue
                if match[1] is None:
                    config.initial_model_index = sys.maxsize
                    continue
                if (
                    config.initial_model_index is None
                    or int(match[1]) > config.initial_model_index
                ):
                    config.initial_model_index = int(match[1])
                    continue
        if config.initial_model_index is None:
            errmsg = f"{config.initial_model_prefix}: No model snapshot found."
            raise RuntimeError(errmsg)

        if config.initial_model_index == sys.maxsize:
            config.initial_model_index = 0
            infix = ""
        else:
            num_samples = config.initial_model_index
            infix = f".{num_samples}"

        training_state = load_training_state(
            config.initial_model_prefix,
            infix,
            num_samples,
            restart_data=config.optimizer.initialize,
            start_new_epoch=config.start_new_epoch,
        )
        num_samples = training_state.num_samples
        initial_optimizer_steps = training_state.optimizer_steps
        initial_grad_scaler_state = training_state.grad_scaler_state
        if config.replay_buffer_size > 0 and num_samples > 0:
            if not config.optimizer.initialize:
                raise RuntimeError(
                    "Replay checkpoints do not store the shuffle buffer. "
                    "Use optimizer.initialize=true to reuse the weights and restart the data."
                )
            num_samples = 0
            initial_optimizer_steps = 0

        value_encoder_snapshot_path = Path(
            config.initial_model_prefix / f"value-encoder{infix}.pth"
        )
        if not value_encoder_snapshot_path.exists():
            errmsg = f"{value_encoder_snapshot_path}: Does not exist."
            raise RuntimeError(errmsg)
        if not value_encoder_snapshot_path.is_file():
            errmsg = f"{value_encoder_snapshot_path}: Not a file."
            raise RuntimeError(errmsg)

        value_decoder_snapshot_path = Path(
            config.initial_model_prefix / f"value-decoder{infix}.pth"
        )
        if not value_decoder_snapshot_path.exists():
            errmsg = f"{value_decoder_snapshot_path}: Does not exist."
            raise RuntimeError(errmsg)
        if not value_decoder_snapshot_path.is_file():
            errmsg = f"{value_decoder_snapshot_path}: Not a file."
            raise RuntimeError(errmsg)

        q1_source_encoder_snapshot_path = Path(
            config.initial_model_prefix / f"q1-source-encoder{infix}.pth"
        )
        if not q1_source_encoder_snapshot_path.exists():
            errmsg = f"{q1_source_encoder_snapshot_path}: Does not exist."
            raise RuntimeError(errmsg)
        if not q1_source_encoder_snapshot_path.is_file():
            errmsg = f"{q1_source_encoder_snapshot_path}: Not a file."
            raise RuntimeError(errmsg)

        q1_source_decoder_snapshot_path = Path(
            config.initial_model_prefix / f"q1-source-decoder{infix}.pth"
        )
        if not q1_source_decoder_snapshot_path.exists():
            errmsg = f"{q1_source_decoder_snapshot_path}: Does not exist."
            raise RuntimeError(errmsg)
        if not q1_source_decoder_snapshot_path.is_file():
            errmsg = f"{q1_source_decoder_snapshot_path}: Not a file."
            raise RuntimeError(errmsg)

        q2_source_encoder_snapshot_path = Path(
            config.initial_model_prefix / f"q2-source-encoder{infix}.pth"
        )
        if not q2_source_encoder_snapshot_path.exists():
            errmsg = f"{q2_source_encoder_snapshot_path}: Does not exist."
            raise RuntimeError(errmsg)
        if not q2_source_encoder_snapshot_path.is_file():
            errmsg = f"{q2_source_encoder_snapshot_path}: Not a file."
            raise RuntimeError(errmsg)

        q2_source_decoder_snapshot_path = Path(
            config.initial_model_prefix / f"q2-source-decoder{infix}.pth"
        )
        if not q2_source_decoder_snapshot_path.exists():
            errmsg = f"{q2_source_decoder_snapshot_path}: Does not exist."
            raise RuntimeError(errmsg)
        if not q2_source_decoder_snapshot_path.is_file():
            errmsg = f"{q2_source_decoder_snapshot_path}: Not a file."
            raise RuntimeError(errmsg)

        q1_target_encoder_snapshot_path = Path(
            config.initial_model_prefix / f"q1-target-encoder{infix}.pth"
        )
        if not q1_target_encoder_snapshot_path.exists():
            errmsg = f"{q1_target_encoder_snapshot_path}: Does not exist."
            raise RuntimeError(errmsg)
        if not q1_target_encoder_snapshot_path.is_file():
            errmsg = f"{q1_target_encoder_snapshot_path}: Not a file."
            raise RuntimeError(errmsg)

        q1_target_decoder_snapshot_path = Path(
            config.initial_model_prefix / f"q1-target-decoder{infix}.pth"
        )
        if not q1_target_decoder_snapshot_path.exists():
            errmsg = f"{q1_target_decoder_snapshot_path}: Does not exist."
            raise RuntimeError(errmsg)
        if not q1_target_decoder_snapshot_path.is_file():
            errmsg = f"{q1_target_decoder_snapshot_path}: Not a file."
            raise RuntimeError(errmsg)

        q2_target_encoder_snapshot_path = Path(
            config.initial_model_prefix / f"q2-target-encoder{infix}.pth"
        )
        if not q2_target_encoder_snapshot_path.exists():
            errmsg = f"{q2_target_encoder_snapshot_path}: Does not exist."
            raise RuntimeError(errmsg)
        if not q2_target_encoder_snapshot_path.is_file():
            errmsg = f"{q2_target_encoder_snapshot_path}: Not a file."
            raise RuntimeError(errmsg)

        q2_target_decoder_snapshot_path = Path(
            config.initial_model_prefix / f"q2-target-decoder{infix}.pth"
        )
        if not q2_target_decoder_snapshot_path.exists():
            errmsg = f"{q2_target_decoder_snapshot_path}: Does not exist."
            raise RuntimeError(errmsg)
        if not q2_target_decoder_snapshot_path.is_file():
            errmsg = f"{q2_target_decoder_snapshot_path}: Not a file."
            raise RuntimeError(errmsg)

        value_optimizer_snapshot_path = Path(
            config.initial_model_prefix / f"value-optimizer{infix}.pth"
        )
        if (
            not value_optimizer_snapshot_path.is_file()
            or config.optimizer.initialize
        ):
            value_optimizer_snapshot_path = None

        q1_optimizer_snapshot_path = Path(
            config.initial_model_prefix / f"q1-optimizer{infix}.pth"
        )
        if (
            not q1_optimizer_snapshot_path.is_file()
            or config.optimizer.initialize
        ):
            q1_optimizer_snapshot_path = None

        q2_optimizer_snapshot_path = Path(
            config.initial_model_prefix / f"q2-optimizer{infix}.pth"
        )
        if (
            not q2_optimizer_snapshot_path.is_file()
            or config.optimizer.initialize
        ):
            q2_optimizer_snapshot_path = None

        value_lr_scheduler_snapshot_path = Path(
            config.initial_model_prefix / f"value-lr-scheduler{infix}.pth"
        )
        if value_optimizer_snapshot_path is None or (
            config.optimizer.warmup_steps == 0
            and config.optimizer.annealing_steps == 0
        ):
            value_lr_scheduler_snapshot_path = None
        else:
            if not value_lr_scheduler_snapshot_path.exists():
                errmsg = f"{value_lr_scheduler_snapshot_path}: Does not exist."
                raise RuntimeError(errmsg)
            if not value_lr_scheduler_snapshot_path.is_file():
                errmsg = f"{value_lr_scheduler_snapshot_path}: Not a file."
                raise RuntimeError(errmsg)

        q1_lr_scheduler_snapshot_path = Path(
            config.initial_model_prefix / f"q1-lr-scheduler{infix}.pth"
        )
        if q1_optimizer_snapshot_path is None or (
            config.optimizer.warmup_steps == 0
            and config.optimizer.annealing_steps == 0
        ):
            q1_lr_scheduler_snapshot_path = None
        else:
            # Older versions wrote these two files with underscores.
            legacy_scheduler_path = (
                config.initial_model_prefix / f"q1_lr_scheduler{infix}.pth"
            )
            if (
                not q1_lr_scheduler_snapshot_path.exists()
                and legacy_scheduler_path.is_file()
            ):
                q1_lr_scheduler_snapshot_path = legacy_scheduler_path
            if not q1_lr_scheduler_snapshot_path.exists():
                errmsg = f"{q1_lr_scheduler_snapshot_path}: Does not exist."
                raise RuntimeError(errmsg)
            if not q1_lr_scheduler_snapshot_path.is_file():
                errmsg = f"{q1_lr_scheduler_snapshot_path}: Not a file."
                raise RuntimeError(errmsg)

        q2_lr_scheduler_snapshot_path = Path(
            config.initial_model_prefix / f"q2-lr-scheduler{infix}.pth"
        )
        if q2_optimizer_snapshot_path is None or (
            config.optimizer.warmup_steps == 0
            and config.optimizer.annealing_steps == 0
        ):
            q2_lr_scheduler_snapshot_path = None
        else:
            # Older versions wrote these two files with underscores.
            legacy_scheduler_path = (
                config.initial_model_prefix / f"q2_lr_scheduler{infix}.pth"
            )
            if (
                not q2_lr_scheduler_snapshot_path.exists()
                and legacy_scheduler_path.is_file()
            ):
                q2_lr_scheduler_snapshot_path = legacy_scheduler_path
            if not q2_lr_scheduler_snapshot_path.exists():
                errmsg = f"{q2_lr_scheduler_snapshot_path}: Does not exist."
                raise RuntimeError(errmsg)
            if not q2_lr_scheduler_snapshot_path.is_file():
                errmsg = f"{q2_lr_scheduler_snapshot_path}: Not a file."
                raise RuntimeError(errmsg)

    if not config.reward_plugin.exists():
        errmsg = f"{config.reward_plugin}: Does not exist."
        raise RuntimeError(errmsg)
    if not config.reward_plugin.is_file():
        errmsg = f"{config.reward_plugin}: Not a file."
        raise RuntimeError(errmsg)

    if not math.isfinite(config.discount_factor) or not 0.0 <= config.discount_factor <= 1.0:
        errmsg = (
            f"{config.discount_factor}: An invalid value for"
            " `discount_factor`."
        )
        raise RuntimeError(errmsg)

    if not math.isfinite(config.expectile) or config.expectile <= 0.0 or 1.0 <= config.expectile:
        errmsg = f"{config.expectile}: An invalid value for `expectile`."
        raise RuntimeError(errmsg)

    if config.batch_size <= 0:
        errmsg = (
            f"{config.batch_size}: `batch_size` must be a positive integer."
        )
        raise RuntimeError(errmsg)
    if config.batch_size % world_size != 0:
        errmsg = (
            f"`batch_size` must be divisible by the world size ({world_size})."
        )
        raise RuntimeError(errmsg)

    if config.gradient_accumulation_steps <= 0:
        errmsg = (
            f"{config.gradient_accumulation_steps}: "
            "`gradient_accumulation_steps` must be a positive integer."
        )
        raise RuntimeError(errmsg)

    if not math.isfinite(config.q_max_gradient_norm) or config.q_max_gradient_norm <= 0.0:
        errmsg = (
            f"{config.q_max_gradient_norm}: `q_max_gradient_norm` must be a "
            "positive real number."
        )
        raise RuntimeError(errmsg)

    if not math.isfinite(config.v_max_gradient_norm) or config.v_max_gradient_norm <= 0.0:
        errmsg = (
            f"{config.v_max_gradient_norm}: `v_max_gradient_norm` must be a "
            "positive real number."
        )
        raise RuntimeError(errmsg)

    _config.optimizer.validate(config.optimizer)

    if config.target_update_interval <= 0:
        errmsg = (
            f"{config.target_update_interval}: "
            "`target_update_interval` must be a positive integer."
        )
        raise RuntimeError(errmsg)

    if not math.isfinite(config.target_update_rate) or config.target_update_rate <= 0.0 or config.target_update_rate > 1.0:
        errmsg = (
            f"{config.target_update_rate}: `target_update_rate` must be a "
            "real value within the range (0.0, 1.0]."
        )
        raise RuntimeError(errmsg)

    if config.snapshot_interval < 0:
        errmsg = (
            f"{config.snapshot_interval}: `snapshot_interval` must be a"
            " non-negative integer."
        )
        raise RuntimeError(errmsg)

    decision_recipe = decision_checkpoint.recipe(config, "iql", dtype=dtype, amp_dtype=amp_dtype)
    initial_rng_state = decision_checkpoint.validate_resume(config, decision_recipe)

    output_prefix = Path(HydraConfig.get().runtime.output_dir)

    if rank == 0:
        logging.info("Model type: implicit Q-learning (IQL)")

        _config.device.dump(
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            device=device,
            dtype=dtype,
            amp_dtype=amp_dtype,
        )

        logging.info("Training data: %s", config.training_data)
        if num_samples > 0:
            logging.info(
                "# of training samples consumed so far: %d", num_samples
            )
        logging.info(
            "Training data is contiguous: %s", config.contiguous_training_data
        )
        if config.rewrite_rooms is not None:
            logging.info(
                "Rewrite the rooms in the training data to: %d",
                config.rewrite_rooms,
            )
        if config.rewrite_grades is not None:
            logging.info(
                "Rewrite the grades in the training data to: %d",
                config.rewrite_grades,
            )
        logging.info("# of workers: %d", config.num_workers)
        if config.replay_buffer_size > 0:
            logging.info("Replay buffer size: %d", config.replay_buffer_size)

        _config.encoder.dump(config.encoder)

        _config.decoder.dump(config.decoder)

        if config.initial_model_prefix is not None:
            logging.info(
                "Initial model prefix: %s", config.initial_model_prefix
            )
            logging.info("Initlal model index: %d", config.initial_model_index)
            if config.optimizer.initialize:
                logging.info("(Will not load optimizer)")

        logging.info("Reward plugin: %s", config.reward_plugin)
        logging.info("Double Q-learning: %s", config.double_q_learning)
        logging.info("Discount factor: %f", config.discount_factor)
        logging.info("Expectile: %f", config.expectile)
        logging.info("Checkpointing: %s", config.checkpointing)
        logging.info("Batch size: %d", config.batch_size)
        logging.info(
            "# of steps for gradient accumulation: %d",
            config.gradient_accumulation_steps,
        )
        logging.info(
            "Virtual batch size: %d",
            config.batch_size * config.gradient_accumulation_steps,
        )
        logging.info(
            "Norm threshold for gradient clipping on Q: %E",
            config.q_max_gradient_norm,
        )
        logging.info(
            "Norm threshold for gradient clipping on V: %E",
            config.v_max_gradient_norm,
        )

        _config.optimizer.dump(config.optimizer)

        logging.info(
            "Target update interval: %d", config.target_update_interval
        )
        logging.info("Target update rate: %f", config.target_update_rate)

        if config.initial_model_prefix is not None:
            logging.info(
                "Initial value encoder snapshot: %s",
                value_encoder_snapshot_path,
            )
            logging.info(
                "Initial Q1 source encoder network snapshot: %s",
                q1_source_encoder_snapshot_path,
            )
            logging.info(
                "Initial Q1 source decoder network snapshot: %s",
                q1_source_decoder_snapshot_path,
            )
            logging.info(
                "Initial Q2 source encoder network snapshot: %s",
                q2_source_encoder_snapshot_path,
            )
            logging.info(
                "Initial Q2 source decoder network snapshot: %s",
                q2_source_decoder_snapshot_path,
            )
            logging.info(
                "Initial Q1 target encoder network snapshot: %s",
                q1_target_encoder_snapshot_path,
            )
            logging.info(
                "Initial Q1 target decoder network snapshot: %s",
                q1_target_decoder_snapshot_path,
            )
            logging.info(
                "Initial Q2 target encoder network snapshot: %s",
                q2_target_encoder_snapshot_path,
            )
            logging.info(
                "Initial Q2 target decoder network snapshot: %s",
                q2_target_decoder_snapshot_path,
            )
            if value_optimizer_snapshot_path is not None:
                logging.info(
                    "Initial value optimizer snapshot: %s",
                    value_optimizer_snapshot_path,
                )
                logging.info(
                    "Initial value LR scheduler snapshot: %s",
                    value_lr_scheduler_snapshot_path,
                )
            if q1_optimizer_snapshot_path is not None:
                logging.info(
                    "Initial Q1 optimizer snapshot: %s",
                    q1_optimizer_snapshot_path,
                )
                logging.info(
                    "Initial Q1 LR scheduler snapshot: %s",
                    q1_lr_scheduler_snapshot_path,
                )
            if q2_optimizer_snapshot_path is not None:
                logging.info(
                    "Initial Q2 optimizer snapshot: %s",
                    q2_optimizer_snapshot_path,
                )
                logging.info(
                    "Initial Q2 LR scheduler snapshot: %s",
                    q2_lr_scheduler_snapshot_path,
                )

        logging.info("Output prefix: %s", output_prefix)
        if config.snapshot_interval == 0:
            logging.info("Snapshot interval: N/A")
        else:
            logging.info("Snapshot interval: %d", config.snapshot_interval)

    if world_size >= 2:
        init_process_group(backend="nccl" if device.type == "cuda" else "gloo")

    value_encoder = make_backbone(
        config.encoder, checkpointing=config.checkpointing, dtype=dtype
    )
    value_encoder_tdm = TensorDictModule(
        value_encoder,
        in_keys=["sparse", "numeric", "progression", "candidates"],  # type: ignore
        out_keys=["encode"],  # type: ignore
    )
    value_decoder = make_state_head(
        config.decoder, input_dimension=config.encoder.dimension,
        architecture=config.encoder.architecture, dtype=dtype,
        final_rank=config.final_rank_weight > 0,
    )
    value_decoder.zero_output()
    value_output_keys = ["state_value"]
    if config.final_rank_weight > 0:
        value_output_keys.append("final_rank_logits")
    value_decoder_tdm = TensorDictModule(
        value_decoder,
        in_keys=["encode"],  # type: ignore
        out_keys=value_output_keys,  # type: ignore
    )
    value_network = TensorDictSequential(value_encoder_tdm, value_decoder_tdm)
    if world_size >= 2:
        value_network.to(device=device)
        for _param in value_network.parameters():
            broadcast(_param.data, src=0)
        value_network.to(device="cpu")

    head_extra = (
        {"head_type": getattr(config.encoder, "head_type", "factorized")}
        if config.encoder.architecture == "structured_dual_v2"
        else {}
    )
    q1_source_encoder = make_backbone(
        config.encoder, checkpointing=config.checkpointing, dtype=dtype
    )
    q1_source_encoder_tdm = TensorDictModule(
        q1_source_encoder,
        in_keys=["sparse", "numeric", "progression", "candidates"],  # type: ignore
        out_keys=["encode"],  # type: ignore
    )
    q1_source_decoder = make_candidate_head(
        config.decoder, input_dimension=config.encoder.dimension,
        architecture=config.encoder.architecture, dtype=dtype, **head_extra,
    )
    q1_source_decoder.zero_output()
    q1_source_decoder_tdm = TensorDictModule(
        q1_source_decoder,
        in_keys=candidate_head_keys(config.encoder.architecture, config.decoder),  # type: ignore
        out_keys=["action_value"],  # type: ignore
    )
    q1_source_network = TensorDictSequential(
        q1_source_encoder_tdm, q1_source_decoder_tdm
    )
    if world_size >= 2:
        q1_source_network.to(device=device)
        for _param in q1_source_network.parameters():
            broadcast(_param.data, src=0)
        q1_source_network.to(device="cpu")

    q2_source_encoder = make_backbone(
        config.encoder, checkpointing=config.checkpointing, dtype=dtype
    )
    q2_source_encoder_tdm = TensorDictModule(
        q2_source_encoder,
        in_keys=["sparse", "numeric", "progression", "candidates"],  # type: ignore
        out_keys=["encode"],  # type: ignore
    )
    q2_source_decoder = make_candidate_head(
        config.decoder, input_dimension=config.encoder.dimension,
        architecture=config.encoder.architecture, dtype=dtype, **head_extra,
    )
    q2_source_decoder.zero_output()
    q2_source_decoder_tdm = TensorDictModule(
        q2_source_decoder,
        in_keys=candidate_head_keys(config.encoder.architecture, config.decoder),  # type: ignore
        out_keys=["action_value"],  # type: ignore
    )
    q2_source_network = TensorDictSequential(
        q2_source_encoder_tdm, q2_source_decoder_tdm
    )
    if world_size >= 2:
        q2_source_network.to(device=device)
        for _param in q2_source_network.parameters():
            broadcast(_param.data, src=0)
        q2_source_network.to(device="cpu")

    q1_target_encoder = make_backbone(
        config.encoder, checkpointing=config.checkpointing, dtype=dtype
    )
    q1_target_encoder_tdm = TensorDictModule(
        q1_target_encoder,
        in_keys=["sparse", "numeric", "progression", "candidates"],  # type: ignore
        out_keys=["encode"],  # type: ignore
    )
    q1_target_decoder = make_candidate_head(
        config.decoder, input_dimension=config.encoder.dimension,
        architecture=config.encoder.architecture, dtype=dtype, **head_extra,
    )
    q1_target_decoder_tdm = TensorDictModule(
        q1_target_decoder,
        in_keys=candidate_head_keys(config.encoder.architecture, config.decoder),  # type: ignore
        out_keys=["action_value"],  # type: ignore
    )
    q1_target_network = TensorDictSequential(
        q1_target_encoder_tdm, q1_target_decoder_tdm
    )
    with torch.no_grad():
        for _param, _param_target in zip(
            q1_source_network.parameters(), q1_target_network.parameters()
        ):
            _param_target.copy_(_param)

    q2_target_encoder = make_backbone(
        config.encoder, checkpointing=config.checkpointing, dtype=dtype
    )
    q2_target_encoder_tdm = TensorDictModule(
        q2_target_encoder,
        in_keys=["sparse", "numeric", "progression", "candidates"],  # type: ignore
        out_keys=["encode"],  # type: ignore
    )
    q2_target_decoder = make_candidate_head(
        config.decoder, input_dimension=config.encoder.dimension,
        architecture=config.encoder.architecture, dtype=dtype, **head_extra,
    )
    q2_target_decoder_tdm = TensorDictModule(
        q2_target_decoder,
        in_keys=candidate_head_keys(config.encoder.architecture, config.decoder),  # type: ignore
        out_keys=["action_value"],  # type: ignore
    )
    q2_target_network = TensorDictSequential(
        q2_target_encoder_tdm, q2_target_decoder_tdm
    )
    with torch.no_grad():
        for _param, _param_target in zip(
            q2_source_network.parameters(), q2_target_network.parameters()
        ):
            _param_target.copy_(_param)

    model_to_save = TwinQActor(
        q1_target_network, q2_target_network, return_values=True,
        tie_break_by_action_id=config.encoder.architecture in ("dense_decoder", "structured_dual_v2"),
    )
    model_to_save_tdm = TensorDictModule(
        model_to_save,
        in_keys=["sparse", "numeric", "progression", "candidates"],  # type: ignore
        out_keys=["action", "action_value"],  # type: ignore
    )

    if config.bc_initial_model is not None:
        teacher = load_model(config.bc_initial_model, map_location=torch.device("cpu"))
        for body, head in (
            (value_encoder, value_decoder),
            (q1_source_encoder, q1_source_decoder), (q2_source_encoder, q2_source_decoder),
            (q1_target_encoder, q1_target_decoder), (q2_target_encoder, q2_target_decoder),
        ):
            transfer_bc_features(body, head, teacher)
        # Identical transferred features plus two zero Q outputs would keep
        # both deterministic critics identical forever. Give each its own
        # fresh readout; never copy the BC action logits into a value function.
        for head in (q1_source_decoder, q2_source_decoder):
            out_layer = (
                head.layers[-1] if hasattr(head, "layers")
                else (head.mlp[-1] if getattr(head, "mlp", None) is not None else head.flat_proj)
            )
            nn.init.normal_(out_layer.weight, std=0.02)
            if out_layer.bias is not None:
                nn.init.zeros_(out_layer.bias)
        q1_target_network.load_state_dict(q1_source_network.state_dict())
        q2_target_network.load_state_dict(q2_source_network.state_dict())
        del teacher

    if config.encoder.load_from is not None:
        assert config.initial_model_prefix is None
        assert config.initial_model_index is None

        encoder_state_dict = torch.load(
            config.encoder.load_from, map_location="cpu", weights_only=True
        )
        value_encoder.load_state_dict(encoder_state_dict)
        q1_source_encoder.load_state_dict(encoder_state_dict)
        q2_source_encoder.load_state_dict(encoder_state_dict)
        q1_target_encoder.load_state_dict(encoder_state_dict)
        q2_target_encoder.load_state_dict(encoder_state_dict)

    if config.initial_model_prefix is not None:
        assert config.encoder.load_from is None
        assert value_encoder_snapshot_path is not None
        assert value_decoder_snapshot_path is not None
        assert q1_source_encoder_snapshot_path is not None
        assert q1_source_decoder_snapshot_path is not None
        assert q2_source_encoder_snapshot_path is not None
        assert q2_source_decoder_snapshot_path is not None
        assert q1_target_encoder_snapshot_path is not None
        assert q1_target_decoder_snapshot_path is not None
        assert q2_target_encoder_snapshot_path is not None
        assert q2_target_decoder_snapshot_path is not None

        value_encoder_state_dict = torch.load(
            value_encoder_snapshot_path, map_location="cpu", weights_only=True
        )
        value_encoder.load_state_dict(value_encoder_state_dict)
        value_decoder_state_dict = torch.load(
            value_decoder_snapshot_path, map_location="cpu", weights_only=True
        )
        value_decoder.load_state_dict(value_decoder_state_dict)

        q1_source_encoder_state_dict = torch.load(
            q1_source_encoder_snapshot_path,
            map_location="cpu",
            weights_only=True,
        )
        q1_source_encoder.load_state_dict(q1_source_encoder_state_dict)
        q1_source_decoder_state_dict = torch.load(
            q1_source_decoder_snapshot_path,
            map_location="cpu",
            weights_only=True,
        )
        q1_source_decoder.load_state_dict(q1_source_decoder_state_dict)

        q2_source_encoder_state_dict = torch.load(
            q2_source_encoder_snapshot_path,
            map_location="cpu",
            weights_only=True,
        )
        q2_source_encoder.load_state_dict(q2_source_encoder_state_dict)
        q2_source_decoder_state_dict = torch.load(
            q2_source_decoder_snapshot_path,
            map_location="cpu",
            weights_only=True,
        )
        q2_source_decoder.load_state_dict(q2_source_decoder_state_dict)

        q1_target_encoder_state_dict = torch.load(
            q1_target_encoder_snapshot_path,
            map_location="cpu",
            weights_only=True,
        )
        q1_target_encoder.load_state_dict(q1_target_encoder_state_dict)
        q1_target_decoder_state_dict = torch.load(
            q1_target_decoder_snapshot_path,
            map_location="cpu",
            weights_only=True,
        )
        q1_target_decoder.load_state_dict(q1_target_decoder_state_dict)

        q2_target_encoder_state_dict = torch.load(
            q2_target_encoder_snapshot_path,
            map_location="cpu",
            weights_only=True,
        )
        q2_target_encoder.load_state_dict(q2_target_encoder_state_dict)
        q2_target_decoder_state_dict = torch.load(
            q2_target_decoder_snapshot_path,
            map_location="cpu",
            weights_only=True,
        )
        q2_target_decoder.load_state_dict(q2_target_decoder_state_dict)

    from kanachan.nn.structured_dual_decoder import StructuredDualDecoder

    value_network.requires_grad_(True)
    for _mod in value_network.modules():
        if isinstance(_mod, StructuredDualDecoder):
            _mod.freeze_static_inactive_params(use_d1_seq=False)
    value_network.train()
    value_network.to(device=device, dtype=dtype)
    if world_size >= 2:
        value_network = DistributedDataParallel(value_network)
        value_network = nn.SyncBatchNorm.convert_sync_batchnorm(value_network)

    q1_source_network.requires_grad_(True)
    for _mod in q1_source_network.modules():
        if isinstance(_mod, StructuredDualDecoder):
            _mod.freeze_static_inactive_params(use_d1_seq=False)
    q1_source_network.train()
    q1_source_network.to(device=device, dtype=dtype)
    if world_size >= 2:
        q1_source_network = DistributedDataParallel(q1_source_network)
        q1_source_network = nn.SyncBatchNorm.convert_sync_batchnorm(
            q1_source_network
        )

    q2_source_network.requires_grad_(True)
    for _mod in q2_source_network.modules():
        if isinstance(_mod, StructuredDualDecoder):
            _mod.freeze_static_inactive_params(use_d1_seq=False)
    q2_source_network.train()
    q2_source_network.to(device=device, dtype=dtype)
    if world_size >= 2:
        q2_source_network = DistributedDataParallel(q2_source_network)
        q2_source_network = nn.SyncBatchNorm.convert_sync_batchnorm(
            q2_source_network
        )

    q1_target_network.requires_grad_(False)
    q1_target_network.eval()
    q1_target_network.to(device=device, dtype=dtype)

    q2_target_network.requires_grad_(False)
    q2_target_network.eval()
    q2_target_network.to(device=device, dtype=dtype)

    if world_size >= 2:
        # BC transfer can reinitialize Q after the earlier broadcasts. DDP
        # has now synchronized the sources; synchronize the independent
        # targets too, before they supervise V. Broadcast loaded targets on
        # resume instead of copying sources over their saved Polyak lag.
        with torch.no_grad():
            for target_network in (q1_target_network, q2_target_network):
                for tensor in (
                    *target_network.parameters(), *target_network.buffers()
                ):
                    broadcast(tensor, src=0)

    value_optimizer, value_lr_scheduler = _config.optimizer.create(
        device.type, config.optimizer, value_network
    )
    q1_optimizer, q1_lr_scheduler = _config.optimizer.create(
        device.type, config.optimizer, q1_source_network
    )
    q2_optimizer, q2_lr_scheduler = _config.optimizer.create(
        device.type, config.optimizer, q2_source_network
    )

    if config.initial_model_prefix is not None:
        if value_optimizer_snapshot_path is not None:
            value_optimizer_state_dict = torch.load(
                value_optimizer_snapshot_path,
                map_location="cpu",
                weights_only=True,
            )
            value_optimizer.load_state_dict(value_optimizer_state_dict)
            move_optimizer_state(value_optimizer)
        if value_lr_scheduler_snapshot_path is not None:
            assert value_lr_scheduler is not None
            value_lr_scheduler_state_dict = torch.load(
                value_lr_scheduler_snapshot_path,
                map_location="cpu",
                weights_only=True,
            )
            value_lr_scheduler.load_state_dict(value_lr_scheduler_state_dict)

        if q1_optimizer_snapshot_path is not None:
            q1_optimizer_state_dict = torch.load(
                q1_optimizer_snapshot_path,
                map_location="cpu",
                weights_only=True,
            )
            q1_optimizer.load_state_dict(q1_optimizer_state_dict)
            move_optimizer_state(q1_optimizer)
        if q1_lr_scheduler_snapshot_path is not None:
            assert q1_lr_scheduler is not None
            q1_lr_scheduler_state_dict = torch.load(
                q1_lr_scheduler_snapshot_path,
                map_location="cpu",
                weights_only=True,
            )
            q1_lr_scheduler.load_state_dict(q1_lr_scheduler_state_dict)

        if q2_optimizer_snapshot_path is not None:
            q2_optimizer_state_dict = torch.load(
                q2_optimizer_snapshot_path,
                map_location="cpu",
                weights_only=True,
            )
            q2_optimizer.load_state_dict(q2_optimizer_state_dict)
            move_optimizer_state(q2_optimizer)
        if q2_lr_scheduler_snapshot_path is not None:
            assert q2_lr_scheduler is not None
            q2_lr_scheduler_state_dict = torch.load(
                q2_lr_scheduler_snapshot_path,
                map_location="cpu",
                weights_only=True,
            )
            q2_lr_scheduler.load_state_dict(q2_lr_scheduler_state_dict)

    snapshots_path = output_prefix / "snapshots"

    def snapshot_writer(
        num_samples: int | None = None,
        *,
        resume_num_samples: int | None = None,
        optimizer_steps: int = 0,
        cursor_is_exact: bool = True,
        grad_scaler_state: dict | None = None,
    ) -> None:
        snapshots_path.mkdir(parents=True, exist_ok=True)

        infix = "" if num_samples is None else f".{num_samples}"

        torch.save(
            value_encoder.state_dict(),
            snapshots_path / f"value-encoder{infix}.pth",
        )
        torch.save(
            value_decoder.state_dict(),
            snapshots_path / f"value-decoder{infix}.pth",
        )
        torch.save(
            q1_source_encoder.state_dict(),
            snapshots_path / f"q1-source-encoder{infix}.pth",
        )
        torch.save(
            q1_source_decoder.state_dict(),
            snapshots_path / f"q1-source-decoder{infix}.pth",
        )
        torch.save(
            q2_source_encoder.state_dict(),
            snapshots_path / f"q2-source-encoder{infix}.pth",
        )
        torch.save(
            q2_source_decoder.state_dict(),
            snapshots_path / f"q2-source-decoder{infix}.pth",
        )
        torch.save(
            q1_target_encoder.state_dict(),
            snapshots_path / f"q1-target-encoder{infix}.pth",
        )
        torch.save(
            q1_target_decoder.state_dict(),
            snapshots_path / f"q1-target-decoder{infix}.pth",
        )
        torch.save(
            q2_target_encoder.state_dict(),
            snapshots_path / f"q2-target-encoder{infix}.pth",
        )
        torch.save(
            q2_target_decoder.state_dict(),
            snapshots_path / f"q2-target-decoder{infix}.pth",
        )
        torch.save(
            value_optimizer.state_dict(),
            snapshots_path / f"value-optimizer{infix}.pth",
        )
        if value_lr_scheduler is not None:
            torch.save(
                value_lr_scheduler.state_dict(),
                snapshots_path / f"value-lr-scheduler{infix}.pth",
            )
        torch.save(
            q1_optimizer.state_dict(),
            snapshots_path / f"q1-optimizer{infix}.pth",
        )
        if q1_lr_scheduler is not None:
            torch.save(
                q1_lr_scheduler.state_dict(),
                snapshots_path / f"q1-lr-scheduler{infix}.pth",
            )
        torch.save(
            q2_optimizer.state_dict(),
            snapshots_path / f"q2-optimizer{infix}.pth",
        )
        if q2_lr_scheduler is not None:
            torch.save(
                q2_lr_scheduler.state_dict(),
                snapshots_path / f"q2-lr-scheduler{infix}.pth",
            )

        state = dump_object(
            model_to_save_tdm,
            [dump_object(model_to_save, [
                network_description(q1_target_network, config, dtype=dtype),
                network_description(q2_target_network, config, dtype=dtype),
            ], {"return_values": True,
                "tie_break_by_action_id": config.encoder.architecture in ("dense_decoder", "structured_dual_v2")})],
            {"in_keys": ["sparse", "numeric", "progression", "candidates"],
             "out_keys": ["action", "action_value"]},
        )
        from kanachan.training.online.state import cpu_state

        torch.save(cpu_state(state), snapshots_path / f"model{infix}.kanachan")
        value_to_save = value_network.module if isinstance(value_network, DistributedDataParallel) else value_network
        torch.save(cpu_state(network_description(
            value_to_save, config, dtype=dtype, state=True,
            final_rank=config.final_rank_weight > 0,
        )), snapshots_path / f"value-model{infix}.kanachan")

        cursor = (
            resume_num_samples
            if resume_num_samples is not None
            else num_samples
        )
        assert cursor is not None
        save_training_state(
            snapshots_path,
            infix,
            TrainingState(
                cursor,
                optimizer_steps,
                cursor_is_exact and config.get("replay_buffer_size", 0) == 0,
                grad_scaler_state,
            ),
        )
        decision_checkpoint.save(
            snapshots_path,
            infix,
            decision_recipe,
            algorithm="iql",
            include_cuda=(device.type == "cuda"),
        )

    tensorboard_path = output_prefix / "tensorboard"
    if rank == 0:
        tensorboard_path.mkdir(parents=True, exist_ok=True)

    with (
        SummaryWriter(log_dir=tensorboard_path) if rank == 0 else ExitStack()
    ) as summary_writer:
        if rank == 0:
            summary_writer.add_text(
                "architecture/summary",
                json.dumps(
                    {
                        "training_mode": "legacy_five_net",
                        "architecture": str(config.encoder.architecture),
                        "preset": getattr(config.encoder, "preset", None),
                    },
                    sort_keys=True,
                ),
                0,
            )
        _training(
            training_data=config.training_data,
            contiguous_training_data=config.contiguous_training_data,
            rewrite_rooms=config.rewrite_rooms,
            rewrite_grades=config.rewrite_grades,
            replay_buffer_size=config.replay_buffer_size,
            num_workers=config.num_workers,
            device=device,
            dtype=dtype,
            amp_dtype=amp_dtype,
            value_network=value_network,
            q1_source_network=q1_source_network,
            q2_source_network=q2_source_network,
            q1_target_network=q1_target_network,
            q2_target_network=q2_target_network,
            reward_plugin=config.reward_plugin,
            discount_factor=config.discount_factor,
            expectile=config.expectile,
            batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            v_max_gradient_norm=config.v_max_gradient_norm,
            q_max_gradient_norm=config.q_max_gradient_norm,
            value_optimizer=value_optimizer,
            q1_optimizer=q1_optimizer,
            q2_optimizer=q2_optimizer,
            value_lr_scheduler=value_lr_scheduler,
            q1_lr_scheduler=q1_lr_scheduler,
            q2_lr_scheduler=q2_lr_scheduler,
            target_update_interval=config.target_update_interval,
            target_update_rate=config.target_update_rate,
            snapshot_interval=config.snapshot_interval,
            num_samples=num_samples,
            initial_optimizer_steps=initial_optimizer_steps,
            initial_grad_scaler_state=initial_grad_scaler_state,
            initial_rng_state=initial_rng_state,
            final_rank_weight=config.final_rank_weight,
            summary_writer=summary_writer,
            snapshot_writer=snapshot_writer,
        )


if __name__ == "__main__":
    _main()  # pylint: disable=no-value-for-parameter
    sys.exit(0)
