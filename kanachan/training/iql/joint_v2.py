"""Stage-2 Shared-Backbone Joint IQL + AWR Training & Checkpoint Recovery (§4.4B)."""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch import Tensor
from torch.amp.grad_scaler import GradScaler, OptState
from torch.nn.parallel import DistributedDataParallel

from kanachan.constants import MAX_NUM_ACTION_CANDIDATES, NUM_TYPES_OF_ACTIONS
from kanachan.nn.structured_dual_decoder import (
    ARCHITECTURE_ID,
    structured_v2_schema,
)
from kanachan.nn.structured_iql import (
    JointStructuredIQLModule,
    action_supervision_weights,
    rank_supervision_weights,
)
from kanachan.structured_v2 import (
    CAND_DYN_DIM,
    EVENT_BYTES,
    GLOBAL_FEATS_DIM,
    KANACHAN_ACTION_MANIFEST_SHA256,
    PAD_ACTION_ID,
    PLAYER_FEATS_DIM,
    TILE_FEATS_DIM,
    derive_structured_v2_batch,
    validate_reward_weights,
)
from kanachan.training.core.dataset_fingerprint import (
    ddp_sync_local_call,
    sha256_file_bytes,
)
from kanachan.training.core.optimizers import (
    OptimizerCoverageError,
    consolidate_optimizer_state,
    dummy_ddp_zero_loss,
    finalize_ddp_phase_errors,
    move_optimizer_state,
    sync_ddp_step_status,
    validate_optimizer_parameter_coverage,
)
from kanachan.training.grp import FrozenGRP
from kanachan.training.online.state import atomic_save, capture_rng, cpu_state, restore_rng


def derive_next_structured_v2_batch(
    next_obs: TensorDict | dict[str, Tensor],
    done: Tensor,
    *,
    enable_early_shape_hint: bool = False,
    reward_weights: tuple[float, float, float, float] = (1.5, 0.5, -0.5, -1.5),
) -> dict[str, Tensor]:
    """Precompute CPU ``v2_*`` features for RL ``next`` observations safely across terminal rows."""
    done_cpu = done.detach().to(device="cpu", dtype=torch.bool)
    non_term = ~done_cpu
    bsz = int(done_cpu.shape[0])
    lmax = 1
    sub_feats: dict[str, Tensor] | None = None
    active_idx: Tensor | None = None

    if bool(non_term.any().item()):
        active_idx = non_term.nonzero(as_tuple=False).squeeze(-1)
        sub_feats = derive_structured_v2_batch(
            next_obs["sparse"][active_idx],
            next_obs["numeric"][active_idx],
            next_obs["progression"][active_idx],
            next_obs["candidates"][active_idx],
            enable_early_shape_hint=enable_early_shape_hint,
            reward_weights=reward_weights,
            include_room_level=False,
        )
        lmax = max(1, int(sub_feats["v2_events"].shape[1]))

    cand_ids = torch.full((bsz, MAX_NUM_ACTION_CANDIDATES), PAD_ACTION_ID, dtype=torch.int32)
    cand_ids[:, 0] = 0
    cand_mask = torch.zeros((bsz, MAX_NUM_ACTION_CANDIDATES), dtype=torch.bool)
    cand_mask[:, 0] = True
    out: dict[str, Tensor] = {
        "v2_tile_feats": torch.zeros((bsz, 34, TILE_FEATS_DIM), dtype=torch.float32),
        "v2_events": torch.zeros((bsz, lmax, EVENT_BYTES), dtype=torch.uint8),
        "v2_event_len": torch.ones((bsz,), dtype=torch.int32),
        "v2_global_feats": torch.zeros((bsz, GLOBAL_FEATS_DIM), dtype=torch.float32),
        "v2_player_feats": torch.zeros((bsz, 4, PLAYER_FEATS_DIM), dtype=torch.float32),
        "v2_cand_ids": cand_ids,
        "v2_cand_mask": cand_mask,
        "v2_cand_mode": torch.zeros((bsz, MAX_NUM_ACTION_CANDIDATES), dtype=torch.uint8),
        "v2_cand_dyn": torch.zeros((bsz, MAX_NUM_ACTION_CANDIDATES, CAND_DYN_DIM), dtype=torch.float32),
    }
    if sub_feats is not None and active_idx is not None:
        for key, val in sub_feats.items():
            out[key][active_idx] = val
    return out


def attach_structured_v2_transition_features(
    batch: TensorDict,
    *,
    enable_early_shape_hint: bool = False,
    reward_weights: tuple[float, float, float, float] = (1.5, 0.5, -0.5, -1.5),
) -> TensorDict:
    """Attach CPU-precomputed ``v2_*`` features to both ``batch`` and ``batch['next']``."""
    out = batch.clone(recurse=False)
    if "v2_tile_feats" not in out:
        cur_feats = derive_structured_v2_batch(
            out["sparse"],
            out["numeric"],
            out["progression"],
            out["candidates"],
            enable_early_shape_hint=enable_early_shape_hint,
            reward_weights=reward_weights,
            include_room_level=False,
        )
        for key, val in cur_feats.items():
            out[key] = val
    if "next" in out and "v2_tile_feats" not in out["next"]:
        nxt_feats = derive_next_structured_v2_batch(
            out["next"],
            out["next", "done"],
            enable_early_shape_hint=enable_early_shape_hint,
            reward_weights=reward_weights,
        )
        out["next"] = out["next"].clone(recurse=False)
        for key, val in nxt_feats.items():
            out["next", key] = val
    return out


def build_joint_iql_recipe(
    module: JointStructuredIQLModule,
    *,
    base_lr: float,
    weight_decay: float,
    decoder1_lr_scale: float,
    shared_tile_emb_lr_scale: float | None = None,
    critic_lr_scale: float = 1.0,
    grp: FrozenGRP | None = None,
    data_sha256: str = "",
    source_data_sha256: str = "",
    preprocess_recipe_sha256: str = "",
    training_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    critic_scale_f = float(critic_lr_scale)
    if not math.isfinite(critic_scale_f) or critic_scale_f <= 0.0:
        raise ValueError(
            f"critic_lr_scale must be finite and positive, got {critic_lr_scale}."
        )
    iql_cfg: dict[str, Any] = {
        "expectile": module.expectile,
        "discount_factor": module.discount_factor,
        "awr_inv_temp_beta": module.awr_inv_temp_beta,
        "awr_max_weight": module.awr_max_weight,
        "kl_coef": module.kl_coef,
        "keep_bc_anchor": module.bc_anchor_backbone is not None,
        "target_ema_tau": module.target_ema_tau,
        "ema_backbone": module.ema_backbone,
        "mask_overridden_skips": module.mask_overridden_skips,
        "shared_tile_emb_lr_scale": float(
            decoder1_lr_scale if shared_tile_emb_lr_scale is None else shared_tile_emb_lr_scale
        ),
        "final_rank_weight": module.final_rank_weight,
        "freeze_decoder1": module.freeze_decoder1,
        "freeze_shared_tile_emb": module.freeze_shared_tile_emb,
        "decoder1_lr_scale": float(decoder1_lr_scale),
        "use_cql_quantile_head": module.quantile_q_head is not None,
    }
    if critic_scale_f != 1.0:
        iql_cfg["critic_lr_scale"] = critic_scale_f
    # Keep inactive options compatible with pre-auxiliary checkpoints. The
    # previous rank objective used a different mask and transition denominator.
    if module.final_rank_weight > 0.0:
        iql_cfg["final_rank_supervision"] = "weighted_labels_v2"
    if module.mc_value_weight > 0.0:
        iql_cfg["mc_value_weight"] = float(module.mc_value_weight)
        iql_cfg["mc_value_head"] = "auxiliary"
    if module.awr_warmup_steps > 0:
        iql_cfg["awr_warmup_steps"] = int(module.awr_warmup_steps)
    if module.quantile_q_head is not None:
        iql_cfg["num_quantiles"] = int(module.quantile_q_head.num_quantiles)
        iql_cfg["qr_double_q"] = bool(module.qr_double_q)
        if module.qr_loss_weight != 1.0:
            iql_cfg["qr_loss_weight"] = float(module.qr_loss_weight)
        iql_cfg["quantile_cql_alpha"] = float(module.quantile_cql_alpha)
        iql_cfg["cql_temperature"] = float(module.cql_temperature)
    if module.backbone.head_type == "flat546":
        iql_cfg["q_head_mode"] = "flat546_global"
    if module.bc_anchor_backbone is not None:
        iql_cfg["bc_anchor_reward_weights"] = list(module.bc_anchor_backbone.reward_weights)
    recipe_obj: dict[str, Any] = {
        "format_version": 2,
        "architecture": ARCHITECTURE_ID,
        "manifest_sha256": KANACHAN_ACTION_MANIFEST_SHA256,
        "schema": structured_v2_schema(module.backbone.normalize_cand_branches),
        "backbone": {
            "preset": module.backbone.preset,
            "dimension": module.backbone.dimension,
            "num_heads": module.backbone.num_heads,
            "dim_feedforward": module.backbone.dim_feedforward,
            "n_d1_layers": module.backbone.n_d1_layers,
            "n_d2_layers": module.backbone.n_d2_layers,
            "use_rel_bias": module.backbone.use_rel_bias,
            "cand_self_attn": module.backbone.cand_self_attn,
            "normalize_cand_branches": module.backbone.normalize_cand_branches,
            "head_type": module.backbone.head_type,
            "enable_early_shape_hint": module.backbone.enable_early_shape_hint,
            "reward_weights": list(module.backbone.reward_weights),
            "include_room_level": False,
            "rope_base": module.backbone.rope_base,
        },
        "iql": iql_cfg,
        "grp_sha256": grp.grp_sha256 if grp is not None else None,
        "ruleset_sha256": grp.ruleset_sha256 if grp is not None else None,
        "grp_rank_payoffs": list(grp.rank_payoffs) if grp is not None else None,
        "grp_calibration_report": dict(grp.calibration_report) if grp is not None else None,
        "data_sha256": data_sha256,
        "source_data_sha256": source_data_sha256,
        "preprocess_recipe_sha256": preprocess_recipe_sha256,
        "base_lr": float(base_lr),
        "weight_decay": float(weight_decay),
    }
    if training_config is not None:
        recipe_obj["training_config"] = dict(training_config)
    return recipe_obj


def build_joint_iql_optimizer(
    module: JointStructuredIQLModule,
    *,
    base_lr: float,
    weight_decay: float,
    eps: float = 1e-8,
    decoder1_lr_scale: float = 0.25,
    shared_tile_emb_lr_scale: float | None = None,
    critic_lr_scale: float = 1.0,
    device: torch.device | None = None,
    fused: bool | None = None,
) -> torch.optim.AdamW:
    """Construct AdamW with parameter decay/lr grouping and fused CUDA guard support."""
    dev = device or next(module.parameters()).device
    use_fused = (dev.type == "cuda") if fused is None else bool(fused)
    groups = module.parameter_groups(
        base_lr=base_lr,
        weight_decay=weight_decay,
        decoder1_lr_scale=decoder1_lr_scale,
        shared_tile_emb_lr_scale=shared_tile_emb_lr_scale,
        critic_lr_scale=critic_lr_scale,
    )
    opt = torch.optim.AdamW(groups, eps=float(eps), fused=use_fused)
    validate_optimizer_parameter_coverage(
        module,
        opt,
        inactive_param_ids=module.static_inactive_param_ids(),
        context="build_joint_iql_optimizer",
    )
    return opt


def save_joint_iql_checkpoint(
    ckpt_dir: Path,
    module: JointStructuredIQLModule,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    cursor: int,
    recipe: dict[str, Any],
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_scaler: GradScaler | None = None,
    numerical_stats: dict[str, int] | None = None,
    interval_totals: list[float] | None = None,
    stream_state: Any | None = None,
    export_actor: bool = True,
    shard_stream_states: bool | None = None,
) -> Path:
    """Rank-0 exclusive checkpoint/actor write with sharded per-rank stream state and error sync."""
    raw = module.module if isinstance(module, DistributedDataParallel) else module
    assert isinstance(raw, JointStructuredIQLModule)
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1

    if is_dist and world_size > 1:
        consolidate_optimizer_state(optimizer)

    ckpt_device = next(raw.parameters()).device
    local_rng = capture_rng(include_cuda=(ckpt_device.type == "cuda"))
    if is_dist:
        rng_by_rank: list[Any] = [None] * world_size
        dist.all_gather_object(rng_by_rank, local_rng)
    else:
        rng_by_rank = [local_rng]

    local_has_stream = stream_state is not None
    local_res_size = (
        int(stream_state.get("reservoir_size", 0))
        if isinstance(stream_state, dict)
        else 0
    )
    use_sharded = bool(
        local_has_stream
        and (
            shard_stream_states is True
            or (
                shard_stream_states is None
                and (world_size > 1 or local_res_size >= 8192)
            )
        )
    )
    if is_dist and world_size > 1:
        mode_flags: list[Any] = [None] * world_size
        dist.all_gather_object(mode_flags, (local_has_stream, use_sharded, shard_stream_states is False))
        any_stream = any(bool(m[0]) for m in mode_flags)
        all_stream = all(bool(m[0]) for m in mode_flags)
        if any_stream and not all_stream:
            raise RuntimeError("Inconsistent streaming state presence across DDP ranks during checkpoint save.")
        if any_stream and any(bool(m[2]) for m in mode_flags):
            raise ValueError(
                "Multi-rank DDP streaming IQL checkpoints require sharded per-rank stream states; "
                "shard_stream_states=False is not supported for world_size > 1."
            )
        use_sharded = any(bool(m[1]) for m in mode_flags)
        if any_stream and not use_sharded:
            raise ValueError(
                "Multi-rank DDP streaming IQL checkpoints require sharded per-rank stream states."
            )
    else:
        any_stream = local_has_stream

    gen_id = uuid.uuid4().hex[:12]
    if is_dist and world_size > 1:
        sync_dir_gen: list[Any] = [
            str(Path(ckpt_dir).resolve()) if rank == 0 else "",
            gen_id if rank == 0 else "",
        ]
        dist.broadcast_object_list(sync_dir_gen, src=0)
        target_ckpt_dir = Path(sync_dir_gen[0])
        gen_id = str(sync_dir_gen[1])
    else:
        target_ckpt_dir = Path(ckpt_dir)

    stream_by_rank: list[Any] | None = None
    stream_shards: list[dict[str, Any]] | None = None
    written_shard_path: Path | None = None
    if any_stream:
        if use_sharded:
            shard_name = f"joint-iql-{step}.{gen_id}.stream.rank{rank}.pt"
            shard_path = target_ckpt_dir / shard_name

            def _write_local_shard() -> dict[str, Any]:
                target_ckpt_dir.mkdir(parents=True, exist_ok=True)
                shard_payload = {
                    "format": "kanachan_iql_stream_shard_v1",
                    "step": int(step),
                    "generation": gen_id,
                    "rank": int(rank),
                    "world_size": int(world_size),
                    "stream_state": stream_state,
                }
                atomic_save(shard_path, shard_payload)
                sz, digest = sha256_file_bytes(shard_path)
                return {
                    "rank": int(rank),
                    "generation": gen_id,
                    "filename": shard_name,
                    "bytes": int(sz),
                    "sha256": str(digest),
                }

            try:
                local_meta = ddp_sync_local_call(
                    _write_local_shard,
                    is_ddp=(is_dist and world_size > 1),
                    phase="iql_save_stream_shard",
                )
                written_shard_path = shard_path
            except BaseException:
                shard_path.unlink(missing_ok=True)
                raise
            if is_dist and world_size > 1:
                gathered_meta: list[Any] = [None] * world_size
                dist.all_gather_object(gathered_meta, local_meta)
                stream_shards = [dict(m) for m in gathered_meta]
            else:
                stream_shards = [dict(local_meta)]
        else:
            stream_by_rank = [stream_state]

    ckpt_path = target_ckpt_dir / f"joint-iql-{step}.pt"
    actor_path = target_ckpt_dir / f"model.{step}.kanachan"
    err_holder: list[str | None] = [None]
    committed_main = False

    if rank == 0:
        try:
            target_ckpt_dir.mkdir(parents=True, exist_ok=True)
            if stream_shards is not None:
                for m in stream_shards:
                    sp = target_ckpt_dir / str(m["filename"])
                    if not sp.is_file():
                        raise FileNotFoundError(
                            f"Stream checkpoint shard written by rank {m['rank']} is not visible to rank 0 at {sp}; "
                            "multi-rank sharded IQL checkpoints require a shared filesystem directory."
                        )
                    actual_sz = sp.stat().st_size
                    if actual_sz != int(m["bytes"]):
                        raise RuntimeError(
                            f"Stream checkpoint shard size mismatch on rank 0 for {sp}: "
                            f"expected {m['bytes']}, observed {actual_sz}."
                        )
            stats_clean = {str(k): int(v) for k, v in (numerical_stats or {}).items()}
            payload = {
                "step": int(step),
                "cursor": int(cursor),
                "world_size": int(world_size),
                "recipe": recipe,
                "numerical_stats": stats_clean,
                "interval_totals": interval_totals,
                "model": cpu_state(raw.state_dict()),
                "optimizer": cpu_state(optimizer.state_dict()),
                "scheduler": cpu_state(scheduler.state_dict()) if scheduler is not None else None,
                "grad_scaler": cpu_state(grad_scaler.state_dict())
                if grad_scaler is not None and grad_scaler.is_enabled()
                else None,
                "rng": rng_by_rank[0],
                "rng_by_rank": rng_by_rank,
                "stream_state_by_rank": stream_by_rank,
                "stream_state_shards": stream_shards,
            }
            prev_shard_names: set[str] = set()
            if stream_shards is not None and ckpt_path.is_file():
                try:
                    prev_payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    if isinstance(prev_payload, dict) and isinstance(prev_payload.get("stream_state_shards"), list):
                        for prev_m in prev_payload["stream_state_shards"]:
                            if isinstance(prev_m, dict) and isinstance(prev_m.get("filename"), str):
                                fn = prev_m["filename"]
                                if fn and Path(fn).name == fn:
                                    prev_shard_names.add(fn)
                    del prev_payload
                except Exception:  # noqa: BLE001
                    prev_shard_names.clear()
            atomic_save(ckpt_path, payload)
            committed_main = True
            if stream_shards is not None and prev_shard_names:
                keep_names = {str(m["filename"]) for m in stream_shards}
                for old_name in prev_shard_names - keep_names:
                    try:
                        (target_ckpt_dir / old_name).unlink(missing_ok=True)
                    except OSError:
                        pass
            if export_actor:
                raw.dump_actor(actor_path)
        except BaseException as exc:  # noqa: BLE001
            err_holder[0] = f"{type(exc).__name__}: {exc}"

    commit_flag: list[bool] = [committed_main]
    if is_dist:
        # Synchronizes all ranks after Rank-0 write AND propagates failures without hanging.
        dist.broadcast_object_list(err_holder, src=0)
        dist.broadcast_object_list(commit_flag, src=0)
    if err_holder[0] is not None:
        if not commit_flag[0] and written_shard_path is not None:
            try:
                written_shard_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise RuntimeError(f"Rank-0 checkpoint save failed: {err_holder[0]}")
    return ckpt_path


def peek_joint_iql_checkpoint_anchor_reward_weights(
    ckpt_or_payload: Path | Mapping[str, Any],
) -> tuple[float, float, float, float] | None:
    """Read validated `bc_anchor_reward_weights` from a Joint IQL checkpoint path or preloaded payload."""
    payload = (
        ckpt_or_payload
        if isinstance(ckpt_or_payload, Mapping)
        else torch.load(ckpt_or_payload, map_location="cpu", weights_only=True)
    )
    if not isinstance(payload, Mapping):
        raise ValueError("Joint IQL checkpoint payload must be a dictionary.")
    saved_recipe = payload.get("recipe")
    if not isinstance(saved_recipe, dict):
        raise ValueError("Joint IQL checkpoint missing valid recipe dictionary (Fail-Closed).")
    iql_cfg = saved_recipe.get("iql")
    if not isinstance(iql_cfg, dict) or "bc_anchor_reward_weights" not in iql_cfg:
        return None
    val = iql_cfg.get("bc_anchor_reward_weights")
    if val is None:
        return None
    return validate_reward_weights(val)


def load_joint_iql_checkpoint(
    ckpt_path: Path,
    module: JointStructuredIQLModule,
    optimizer: torch.optim.Optimizer,
    *,
    expected_recipe: dict[str, Any],
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_scaler: GradScaler | None = None,
    map_location: torch.device | str = "cpu",
    stats_out: dict[str, int] | None = None,
    interval_out: list[float] | None = None,
    stream_state_out: list[Any] | None = None,
    preloaded_payload: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Fail-closed restore preserving Target Q Polyak lag, DDP sync, and per-rank RNG/sharded stream."""
    del map_location  # Load on CPU first, then place optimizer state beside module parameters.
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    raw = module.module if isinstance(module, DistributedDataParallel) else module
    assert isinstance(raw, JointStructuredIQLModule)

    def _load_and_validate_local() -> tuple[dict[str, Any], Any | None]:
        payload = (
            preloaded_payload
            if preloaded_payload is not None
            else torch.load(ckpt_path, map_location="cpu", weights_only=True)
        )
        if not isinstance(payload, dict):
            raise ValueError("Joint IQL checkpoint payload must be a dictionary.")
        saved_recipe = payload.get("recipe")
        if not isinstance(saved_recipe, dict):
            raise ValueError("Joint IQL checkpoint missing valid recipe dictionary (Fail-Closed).")
        if saved_recipe.get("source_data_sha256") != expected_recipe.get("source_data_sha256"):
            raise ValueError("Joint IQL resume source_data_sha256 differs (Fail-Closed).")
        if saved_recipe.get("preprocess_recipe_sha256") != expected_recipe.get("preprocess_recipe_sha256"):
            raise ValueError("Joint IQL resume preprocess_recipe_sha256 differs (Fail-Closed).")
        if (
            expected_recipe.get("backbone", {}).get("head_type") == "flat546"
            and saved_recipe.get("iql", {}).get("q_head_mode")
            != expected_recipe.get("iql", {}).get("q_head_mode")
        ):
            raise ValueError(
                "Joint IQL checkpoint uses an incompatible legacy flat546 Q-head layout "
                f"(saved q_head_mode={saved_recipe.get('iql', {}).get('q_head_mode')!r} != "
                f"{expected_recipe.get('iql', {}).get('q_head_mode')!r}); "
                "refusing to load mismatched Q-head parameters (Fail-Closed)."
            )
        if saved_recipe != expected_recipe:
            raise ValueError("Joint IQL resume recipe/manifest/GRP differs (Fail-Closed).")
        if "world_size" in payload and int(payload["world_size"]) != world_size:
            raise ValueError(
                f"Checkpoint world_size={payload['world_size']} does not match current world_size={world_size}."
            )
        saved_sched = payload.get("scheduler")
        if (scheduler is not None) != (saved_sched is not None):
            raise ValueError(
                "Joint IQL resume scheduler configuration differs from checkpoint (Fail-Closed)."
            )
        saved_scaler = payload.get("grad_scaler")
        live_scaler_active = bool(grad_scaler is not None and grad_scaler.is_enabled())
        ckpt_scaler_active = bool(saved_scaler)
        if live_scaler_active != ckpt_scaler_active:
            raise ValueError(
                "Joint IQL resume GradScaler enabled state differs from checkpoint (Fail-Closed)."
            )
        if payload.get("rng_by_rank") is not None:
            if len(payload["rng_by_rank"]) != world_size:
                raise ValueError(
                    f"Checkpoint world_size={len(payload['rng_by_rank'])} does not match current world_size={world_size}."
                )
        elif payload.get("rng") is not None and world_size > 1:
            raise ValueError("Multi-rank DDP resume requires per-rank 'rng_by_rank' state.")

        loaded_stream: Any | None = None
        if stream_state_out is not None:
            if payload.get("stream_state_shards") is not None:
                shards = payload["stream_state_shards"]
                if not isinstance(shards, list) or len(shards) != world_size:
                    raise ValueError(
                        f"Checkpoint stream_state_shards length does not match world_size={world_size}."
                    )
                meta = shards[rank]
                if not isinstance(meta, dict) or int(meta.get("rank", -1)) != rank:
                    raise ValueError(f"Invalid stream shard metadata for rank {rank}.")
                shard_fname = str(meta.get("filename", ""))
                if not shard_fname or Path(shard_fname).name != shard_fname:
                    raise ValueError(f"Invalid stream shard filename for rank {rank}: {shard_fname!r}.")
                shard_path = Path(ckpt_path).parent / shard_fname
                if not shard_path.is_file():
                    raise FileNotFoundError(
                        f"Missing per-rank stream checkpoint shard for rank {rank}: {shard_path}"
                    )
                actual_sz, actual_sha = sha256_file_bytes(shard_path)
                if int(meta["bytes"]) != actual_sz or str(meta["sha256"]).lower() != actual_sha.lower():
                    raise RuntimeError(
                        f"Stream shard integrity check failed for {shard_path}: "
                        f"expected ({meta['bytes']}, {meta['sha256']}), got ({actual_sz}, {actual_sha})."
                    )
                shard_obj = torch.load(shard_path, map_location="cpu", weights_only=True)
                expected_gen = meta.get("generation")
                if (
                    not isinstance(shard_obj, dict)
                    or shard_obj.get("format") != "kanachan_iql_stream_shard_v1"
                    or int(shard_obj.get("rank", -1)) != rank
                    or int(shard_obj.get("world_size", -1)) != world_size
                    or int(shard_obj.get("step", -1)) != int(payload["step"])
                    or (expected_gen is not None and shard_obj.get("generation") != expected_gen)
                ):
                    raise ValueError(f"Corrupted or mismatched stream shard header in {shard_path}.")
                loaded_stream = shard_obj.get("stream_state")
            elif payload.get("stream_state_by_rank") is not None:
                ss_list = payload["stream_state_by_rank"]
                if len(ss_list) != world_size:
                    raise ValueError(
                        f"Checkpoint world_size={len(ss_list)} does not match current world_size={world_size}."
                    )
                loaded_stream = ss_list[rank]
        return payload, loaded_stream

    payload, loaded_stream = ddp_sync_local_call(
        _load_and_validate_local,
        is_ddp=(is_dist and world_size > 1),
        phase="iql_load_checkpoint_validate",
    )

    def _apply_model_local() -> None:
        saved_recipe = payload["recipe"]
        raw.load_state_dict(payload["model"], strict=True)
        saved_anchor_rw = saved_recipe.get("iql", {}).get("bc_anchor_reward_weights")
        if raw.bc_anchor_backbone is not None and saved_anchor_rw is not None:
            raw.bc_anchor_backbone.reward_weights = validate_reward_weights(saved_anchor_rw)

    ddp_sync_local_call(
        _apply_model_local,
        is_ddp=(is_dist and world_size > 1),
        phase="iql_load_checkpoint_apply_model",
    )
    # Preserve Target Q EMA lag across DDP ranks!
    raw.sync_targets_ddp()

    def _apply_rest_local() -> tuple[int, int]:
        optimizer.load_state_dict(payload["optimizer"])
        move_optimizer_state(optimizer)
        saved_sched = payload.get("scheduler")
        if scheduler is not None and saved_sched is not None:
            scheduler.load_state_dict(saved_sched)
        saved_scaler = payload.get("grad_scaler")
        if grad_scaler is not None and grad_scaler.is_enabled() and saved_scaler is not None:
            grad_scaler.load_state_dict(saved_scaler)

        if interval_out is not None:
            interval_out[:] = payload.get("interval_totals") or []
        if stats_out is not None:
            stats_out.clear()
            for k, v in (payload.get("numerical_stats") or {}).items():
                stats_out[str(k)] = int(v)

        if payload.get("rng_by_rank") is not None:
            restore_rng(payload["rng_by_rank"][rank])
        elif payload.get("rng") is not None:
            restore_rng(payload["rng"])

        if stream_state_out is not None and loaded_stream is not None:
            stream_state_out[:] = [loaded_stream]
        return int(payload["step"]), int(payload["cursor"])

    return ddp_sync_local_call(
        _apply_rest_local,
        is_ddp=(is_dist and world_size > 1),
        phase="iql_load_checkpoint_apply_state",
    )


def _compute_grad_norm_and_nonfinite(
    grads: list[Tensor],
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Compute scalar FP32 total L2 gradient norm and non-finite flag with zero host sync."""
    if not grads:
        zero = torch.zeros((), device=device, dtype=torch.float32)
        return zero, torch.zeros((), device=device, dtype=torch.bool)
    per_norms = [torch.linalg.vector_norm(g, ord=2, dtype=torch.float32) for g in grads]
    total_norm = torch.linalg.vector_norm(torch.stack(per_norms), ord=2)
    return total_norm, ~torch.isfinite(total_norm)


# ---------------------------------------------------------------------------
# PyTorch 2.6.0 GradScaler & Autograd Safety Helpers
# ---------------------------------------------------------------------------
# Relied-upon PyTorch 2.6.0 (torch/amp/grad_scaler.py & torch/optim/adamw.py) contract:
# 1. `scaler._per_optimizer_states` maps `id(optimizer)` ->
#    `{"stage": OptState, "found_inf_per_device": dict[torch.device, Tensor]}`.
# 2. `scaler.unscale_(optimizer)` transitions `stage` from `OptState.READY` to
#    `OptState.UNSCALED` and populates `found_inf_per_device` with float32 inf flags.
# 3. For optimizers with `_step_supports_amp_scaling == True` (CUDA `AdamW(fused=True)`),
#    `scaler.step(optimizer)` checks `stage == OptState.UNSCALED`, assigns
#    `optimizer.grad_scale` (preserving pre-set `one_f32`) and `optimizer.found_inf`
#    (sum of `found_inf_per_device`), executes `optimizer.step()`, sets
#    `stage = OptState.STEPPED`, and deletes both attributes afterward.
# 4. For non-fused optimizers (`_step_supports_amp_scaling` unset/False),
#    `scaler._maybe_opt_step` checks `sum(v.item() for v in found_inf_per_device.values())`
#    and skips `optimizer.step()` when non-zero; calling `scaler.update()` directly
#    on host-confirmed bad steps skips `optimizer.step()` uniformly across both paths.
# 5. `scaler.update()` reduces all `found_inf_per_device` tensors into `_scale` and
#    `_growth_tracker` via `torch._amp_update_scale_`, then resets `_per_optimizer_states`
#    back to `OptState.READY` (`defaultdict(_refresh_per_optimizer_state)`).


def expected_inactive_iql_param_ids(module: JointStructuredIQLModule) -> set[int]:
    """Return parameter IDs statically bypassed by preset architecture flags."""
    return module.static_inactive_param_ids()


def _validate_grad_scaler_optimizer_state(
    scaler: GradScaler,
    optimizer: torch.optim.Optimizer,
    *,
    require_unscaled: bool = True,
) -> dict[torch.device, Tensor]:
    """Validate PyTorch 2.6.0 `GradScaler._per_optimizer_states` structure fail-closed."""
    per_states = getattr(scaler, "_per_optimizer_states", None)
    if not isinstance(per_states, Mapping):
        raise RuntimeError(
            "Unsupported GradScaler implementation: missing '_per_optimizer_states' mapping "
            f"(torch={torch.__version__})."
        )
    opt_key = id(optimizer)
    if opt_key not in per_states:
        raise RuntimeError(
            "GradScaler optimizer state missing for optimizer; ensure scaler.unscale_(optimizer) ran."
        )
    opt_state = per_states[opt_key]
    if not isinstance(opt_state, Mapping) or "found_inf_per_device" not in opt_state or "stage" not in opt_state:
        raise RuntimeError(
            "Unexpected GradScaler optimizer state layout; expected 'stage' and "
            f"'found_inf_per_device' keys, got {list(opt_state.keys()) if isinstance(opt_state, Mapping) else type(opt_state)}."
        )
    if require_unscaled and opt_state["stage"] is not OptState.UNSCALED:
        raise RuntimeError(
            f"GradScaler optimizer stage must be OptState.UNSCALED before step/update, got {opt_state['stage']!r}."
        )
    found_map = opt_state["found_inf_per_device"]
    if not isinstance(found_map, dict):
        raise RuntimeError(
            f"Expected 'found_inf_per_device' to be dict, got {type(found_map)}."
        )
    if require_unscaled:
        if not found_map:
            raise RuntimeError("GradScaler 'found_inf_per_device' is empty after unscale_.")
        for dev_key, flag_t in found_map.items():
            if not isinstance(flag_t, Tensor):
                raise RuntimeError(
                    f"GradScaler found_inf entry for {dev_key!r} is not a Tensor: {type(flag_t)}."
                )
    return found_map


def _grad_scaler_detect_nonfinite(
    scaler: GradScaler,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    zero_f32: Tensor,
) -> Tensor:
    """Read per-device overflow flags from `GradScaler` with strict layout validation."""
    found_map = _validate_grad_scaler_optimizer_state(scaler, optimizer, require_unscaled=True)
    scaler_bad = zero_f32 > 1.0
    for val in found_map.values():
        val_f = val.to(device=device, dtype=torch.float32)
        scaler_bad = scaler_bad | (val_f > 0.0) | (~torch.isfinite(val_f))
    return scaler_bad


def _grad_scaler_inject_step_bad(
    scaler: GradScaler,
    optimizer: torch.optim.Optimizer,
    *,
    step_bad: Tensor,
    device: torch.device,
) -> None:
    """Propagate tensorized loss/grad/DDP failure flags into `GradScaler` before step/update."""
    found_map = _validate_grad_scaler_optimizer_state(scaler, optimizer, require_unscaled=True)
    found_inf_f32 = step_bad.to(dtype=torch.float32)
    if found_map:
        for dev_key in list(found_map.keys()):
            cur = found_map[dev_key]
            found_map[dev_key] = torch.maximum(
                cur, found_inf_f32.to(device=cur.device, dtype=cur.dtype)
            )
    else:
        found_map[device] = found_inf_f32


def _grad_scaler_reset_optimizer_state(
    scaler: GradScaler,
    optimizer: torch.optim.Optimizer,
) -> None:
    """Clear per-optimizer `GradScaler` tracking on pre-update fatal errors."""
    if not scaler.is_enabled():
        return
    per_states = getattr(scaler, "_per_optimizer_states", None)
    if isinstance(per_states, dict):
        per_states.pop(id(optimizer), None)


def _ensure_grad_scaler_unscaled_for_ddp_fatal(
    scaler: GradScaler,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    """Ensure `GradScaler` has a valid UNSCALED optimizer state before DDP fatal skip/update."""
    if not scaler.is_enabled():
        return
    per_states = getattr(scaler, "_per_optimizer_states", None)
    opt_key = id(optimizer)
    cur_state = per_states.get(opt_key) if isinstance(per_states, Mapping) else None
    if (
        isinstance(cur_state, Mapping)
        and cur_state.get("stage") is OptState.UNSCALED
        and cur_state.get("found_inf_per_device")
    ):
        return
    first_param: Tensor | None = None
    has_any_grad = False
    for group in optimizer.param_groups:
        for p in group["params"]:
            if first_param is None:
                first_param = p
            if p.grad is not None:
                has_any_grad = True
                break
        if has_any_grad:
            break
    if not has_any_grad:
        if first_param is None:
            raise RuntimeError(
                "GradScaler is enabled under DDP fatal recovery, but optimizer has no parameters."
            )
        first_param.grad = torch.zeros_like(first_param)
    if (
        getattr(scaler, "_scale", None) is None
        or getattr(scaler, "_growth_tracker", None) is None
    ):
        scale_dev = first_param.device if first_param is not None else device
        scaler.scale(torch.zeros((), device=scale_dev, dtype=torch.float32))
    if isinstance(cur_state, Mapping) and cur_state.get("stage") is not OptState.READY:
        _grad_scaler_reset_optimizer_state(scaler, optimizer)
    scaler.unscale_(optimizer)
    _validate_grad_scaler_optimizer_state(scaler, optimizer, require_unscaled=True)


def _collect_reachable_autograd_param_ids(loss: Tensor) -> tuple[set[int], bool]:
    """Walk `loss.grad_fn` with zero CUDA sync to find reachable `AccumulateGrad` parameters."""
    root = loss.grad_fn
    if root is None:
        return set(), False
    seen: set[Any] = set()
    stack: list[Any] = [root]
    reachable: set[int] = set()
    has_reentrant_ckpt = False
    while stack:
        fn = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        if "CheckpointFunction" in type(fn).__name__:
            has_reentrant_ckpt = True
        var = getattr(fn, "variable", None)
        if var is not None:
            reachable.add(id(var))
        for nxt, _ in fn.next_functions:
            if nxt is not None and nxt not in seen:
                stack.append(nxt)
    return reachable, has_reentrant_ckpt


def _optimizer_step_with_grad_scaler(
    scaler: GradScaler,
    optimizer: torch.optim.Optimizer,
    *,
    one_f32: Tensor,
) -> None:
    """Execute `scaler.step(optimizer)` with safe `grad_scale` / `found_inf` cleanup."""
    if not scaler.is_enabled():
        optimizer.step()
        return
    supports_amp = bool(getattr(optimizer, "_step_supports_amp_scaling", False))
    if supports_amp:
        optimizer.grad_scale = one_f32  # type: ignore[attr-defined]
    try:
        scaler.step(optimizer)
    finally:
        if hasattr(optimizer, "grad_scale"):
            del optimizer.grad_scale  # type: ignore[attr-defined]
        if hasattr(optimizer, "found_inf"):
            del optimizer.found_inf  # type: ignore[attr-defined]


def _batch_row_weights_cpu(bcpu: TensorDict | Mapping[str, Any], bsz: int) -> Tensor:
    if "batch_weight" in bcpu:
        bw = bcpu["batch_weight"].detach().to(device="cpu", dtype=torch.float64)
        return bw.expand(bsz) if bw.ndim == 0 else bw.reshape(bsz)
    return torch.ones((bsz,), device="cpu", dtype=torch.float64)


def _local_iql_microgroup_denoms(
    micro_batches: Sequence[TensorDict | Mapping[str, Any]],
    *,
    include_rank: bool = True,
    mask_overridden_skips: bool = True,
) -> tuple[float, float, float, float, float]:
    q_den = kl_den = 0.0
    trans_den = 0.0
    choice_den = 0.0
    rank_den = 0.0
    for bcpu in micro_batches:
        cands = bcpu["candidates"]
        bsz = int(cands.shape[0])
        row_w = _batch_row_weights_cpu(bcpu, bsz)
        has_choice = ((cands < NUM_TYPES_OF_ACTIONS).sum(dim=-1) >= 2).to(
            device="cpu", dtype=torch.float64
        )
        trans_den += float(row_w.sum().item())
        q_w = action_supervision_weights(bcpu, row_w, mask_overridden_skips)
        q_den += float(q_w.sum().item())
        choice_den += float((q_w * has_choice).sum().item())
        kl_den += float((row_w * has_choice).sum().item())
        if include_rank and "next" in bcpu:
            rank_den += float(rank_supervision_weights(bcpu, row_w).sum().item())
    return trans_den, choice_den, rank_den, q_den, kl_den


def _compute_iql_microgroup_denoms(
    micro_batches: Sequence[TensorDict | Mapping[str, Any]],
    *,
    is_dist: bool,
    world_size: int,
    device: torch.device,
    include_rank: bool = True,
    mask_overridden_skips: bool = True,
) -> dict[str, float] | None:
    """Compute global transition, K>=2 choice, and rank-label denominators."""
    if len(micro_batches) <= 1 and not (is_dist and world_size > 1):
        return None
    denoms, *_ = _sync_iql_microgroup_pull_and_denoms(
        micro_batches,
        local_pull_fatal=False,
        is_dist=is_dist,
        world_size=world_size,
        device=device,
        include_rank=include_rank,
        mask_overridden_skips=mask_overridden_skips,
    )
    return denoms


def _sync_iql_microgroup_pull_and_denoms(
    micro_batches: Sequence[TensorDict | Mapping[str, Any]],
    *,
    local_pull_fatal: bool,
    local_exhausted: bool = False,
    is_dist: bool,
    world_size: int,
    device: torch.device,
    include_rank: bool = True,
    mask_overridden_skips: bool = True,
) -> tuple[dict[str, float] | None, bool, int, bool, bool]:
    """Synchronize non-stream pull errors, exhaustion, microgroup length parity, and global denominators in one collective."""
    trans_den, choice_den, rank_den, q_den, kl_den = _local_iql_microgroup_denoms(
        micro_batches, include_rank=include_rank, mask_overridden_skips=mask_overridden_skips
    )
    n_micro = len(micro_batches)
    has_data = 1 if n_micro > 0 else 0
    if not (is_dist and world_size > 1):
        den = (
            {"trans_den": trans_den, "choice_den": choice_den, "rank_den": rank_den,
             "q_den": q_den, "v_den": q_den, "kl_den": kl_den}
            if n_micro > 1
            else None
        )
        return den, bool(local_pull_fatal), has_data, bool(local_exhausted), False
    sync_dev = torch.device("cpu") if dist.get_backend() == "gloo" else device
    vec = torch.tensor(
        [
            trans_den,
            choice_den,
            rank_den,
            q_den,
            kl_den,
            1.0 if local_pull_fatal else 0.0,
            float(has_data),
            1.0 if local_exhausted else 0.0,
            float(n_micro),
            float(n_micro * n_micro),
        ],
        device=sync_dev,
        dtype=torch.float64,
    )
    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    g_trans, g_choice, g_rank, g_q, g_kl, fatal_cnt, active_cnt, exhausted_cnt, sum_n, sum_n_sq = vec.cpu().tolist()
    sum_n_i = int(round(sum_n))
    sum_n_sq_i = int(round(sum_n_sq))
    micro_len_mismatch = (sum_n_sq_i * int(world_size)) != (sum_n_i * sum_n_i)
    return (
        {"trans_den": g_trans, "choice_den": g_choice, "rank_den": g_rank,
         "q_den": g_q, "v_den": g_q, "kl_den": g_kl},
        (int(round(fatal_cnt)) > 0),
        int(round(active_cnt)),
        (int(round(exhausted_cnt)) >= world_size),
        micro_len_mismatch,
    )


def _metrics_from_iql_step_stats(
    stats_vals: Sequence[float],
    *,
    has_qr: bool,
    qr_cql_alpha: float,
    final_rank_weight: float = 0.0,
    mc_value_weight: float = 0.0,
    qr_loss_weight: float = 1.0,
    kl_coef: float = 0.0,
    has_anchor: bool = False,
) -> dict[str, float]:
    """Compute exact global interval Joint-IQL metrics without DDP world-size inflation."""
    (
        trans_den,
        choice_den,
        v_num,
        q_num,
        q_den,
        v_sum,
        q_hat_sum,
        w_sum,
        w_sq_sum,
        clip_hits,
        qr_num,
        cql_num,
        q_sa_sum,
        rank_num,
        rank_den,
        mc_num,
        awr_num,
        kl_num,
        adv_sum,
        kl_den,
        adv_sq_sum,
        td_abs_sum,
        terminal_count,
    ) = (float(x) for x in stats_vals)
    q_inv = 1.0 / max(1e-8, q_den) if q_den > 0 else 0.0
    kl_mean = kl_num / max(1e-8, kl_den) if kl_den > 0 else 0.0
    trans_inv = 1.0 / max(1e-8, trans_den) if trans_den > 0.0 else 0.0
    choice_inv = 1.0 / max(1e-8, choice_den) if choice_den > 0.0 else 0.0
    loss_v = v_num * q_inv  # V and Q share the trusted-action denominator.
    loss_q = q_num * q_inv
    loss_pi = awr_num * choice_inv + (kl_coef * kl_mean if kl_coef > 0 else 0.0)
    awr_ess_ratio = (
        ((w_sum * w_sum) / max(1e-12, choice_den * w_sq_sum))
        if choice_den > 0.0
        else 1.0
    )
    loss_total = loss_v + loss_q + loss_pi
    metrics: dict[str, float] = {
        "loss_v": loss_v,
        "loss_q": loss_q,
        "loss_pi": loss_pi,
        "loss_awr": awr_num * choice_inv,
        "loss_kl": kl_mean,
        "awr_adv_std": math.sqrt(max(0.0, adv_sq_sum * choice_inv - (adv_sum * choice_inv) ** 2)),
        "td_abs_mean": td_abs_sum * q_inv,
        "terminal_count": terminal_count,
        "v_mean": v_sum * trans_inv,
        "q_hat_mean": q_hat_sum * trans_inv,
        "awr_ess_ratio": awr_ess_ratio,
        "awr_clip_frac": clip_hits * choice_inv,
        "awr_weight_mean": w_sum * choice_inv,
        "awr_adv_mean": adv_sum * choice_inv,
        "num_transitions": float(trans_den),
        "num_choice_steps": float(choice_den),
    }
    if has_anchor:
        metrics["anchor_kl"] = kl_mean
    if final_rank_weight > 0.0:
        loss_rank = rank_num / max(1e-8, rank_den) if rank_den > 0.0 else 0.0
        metrics["loss_rank"] = loss_rank
        metrics["rank_den"] = rank_den
        loss_total += final_rank_weight * loss_rank
    if mc_value_weight > 0.0:
        loss_mc = mc_num * trans_inv
        metrics["loss_mc"] = loss_mc
        loss_total += mc_value_weight * loss_mc
    if has_qr:
        qr_loss = qr_num * q_inv
        cql_loss = cql_num * choice_inv
        loss_qr_cql = qr_loss_weight * qr_loss + float(qr_cql_alpha) * cql_loss
        q_mean_chosen = q_sa_sum * q_inv
        loss_total += loss_qr_cql
        metrics["qr_loss"] = qr_loss
        metrics["cql_loss"] = cql_loss
        metrics["q_mean_chosen"] = q_mean_chosen
        metrics["loss_qr_cql"] = loss_qr_cql
    metrics["loss"] = loss_total
    return metrics


def train_joint_iql_batches(
    module: JointStructuredIQLModule,
    batches: Sequence[TensorDict] | Any,
    optimizer: torch.optim.Optimizer,
    *,
    recipe: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    max_grad_norm: float = 1.0,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_scaler: GradScaler | None = None,
    ckpt_dir: Path | None = None,
    checkpoint_every: int = 0,
    resume_from: Path | None = None,
    preloaded_resume_payload: dict[str, Any] | list[dict[str, Any]] | None = None,
    ddp_wrapped: DistributedDataParallel | None = None,
    log_interval: int = 50,
    verify_initial_anchor: bool = False,
    check_finite_interval: int = 50,
    max_nonfinite_steps: int | None = None,
    max_consecutive_nonfinite_steps: int | None = None,
    require_optimizer_progress: bool = False,
    loss_transform: Callable[[Tensor, int], Tensor] | None = None,
    post_backward_hook: Callable[[torch.nn.Module, torch.optim.Optimizer, int], None] | None = None,
    max_steps: int | None = None,
    grad_accum_steps: int = 1,
    summary_writer: Any | None = None,
    log_prefix: str = "iql_v2",
) -> dict[str, Any]:
    """Train JointStructuredIQLModule with strict autograd, DDP, streaming, and pre-update safety guards."""
    import contextlib

    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    raw = module.module if isinstance(module, DistributedDataParallel) else module

    def _validate_local() -> tuple[dict[str, Any], tuple[Any, ...]]:
        if grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1.")
        if max_nonfinite_steps is not None and int(max_nonfinite_steps) < 0:
            raise ValueError(f"max_nonfinite_steps must be >= 0, got {max_nonfinite_steps}.")
        if max_consecutive_nonfinite_steps is not None and int(max_consecutive_nonfinite_steps) < 0:
            raise ValueError(
                f"max_consecutive_nonfinite_steps must be >= 0, got {max_consecutive_nonfinite_steps}."
            )

        assert isinstance(raw, JointStructuredIQLModule)
        if verify_initial_anchor and raw.bc_anchor_backbone is None:
            raise ValueError("Initial transfer verification requires a BC anchor.")
        if getattr(batches, "mask_overridden_skips", raw.mask_overridden_skips) != raw.mask_overridden_skips:
            raise ValueError("IQL stream and model must agree on mask_overridden_skips.")

        stream_grp = getattr(batches, "grp", None)
        if stream_grp is not None:
            if (
                stream_grp.grp_sha256 != recipe.get("grp_sha256")
                or stream_grp.ruleset_sha256 != recipe.get("ruleset_sha256")
            ):
                raise ValueError(
                    "StreamingIQLDataset FrozenGRP identity disagrees with Joint IQL recipe (Fail-Closed)."
                )
        stream_src_sha = getattr(batches, "source_data_sha256", None)
        if stream_src_sha and recipe.get("source_data_sha256") and stream_src_sha != recipe.get("source_data_sha256"):
            raise ValueError(
                "StreamingIQLDataset source_data_sha256 disagrees with Joint IQL recipe (Fail-Closed)."
            )
        stream_prep_sha = getattr(batches, "preprocess_recipe_sha256", None)
        if stream_prep_sha and recipe.get("preprocess_recipe_sha256") and stream_prep_sha != recipe.get("preprocess_recipe_sha256"):
            raise ValueError(
                "StreamingIQLDataset preprocess_recipe_sha256 disagrees with Joint IQL recipe (Fail-Closed)."
            )
        stream_data_sha = getattr(batches, "data_sha256", None)
        if stream_data_sha and recipe.get("data_sha256") and stream_data_sha != recipe.get("data_sha256"):
            raise ValueError(
                "StreamingIQLDataset data_sha256 disagrees with Joint IQL recipe (Fail-Closed)."
            )
        stream_rw = getattr(batches, "reward_weights", None)
        if stream_rw is not None:
            stream_rw_t = tuple(float(x) for x in stream_rw)
            if stream_rw_t != raw.backbone.reward_weights:
                raise ValueError(
                    f"StreamingIQLDataset reward_weights={stream_rw_t} disagrees with "
                    f"JointStructuredIQLModule backbone reward_weights={raw.backbone.reward_weights} (Fail-Closed)."
                )

        inactive_ids = expected_inactive_iql_param_ids(raw)
        validate_optimizer_parameter_coverage(
            raw,
            optimizer,
            inactive_param_ids=inactive_ids,
            context="train_joint_iql_batches",
        )
        expected_active_named = tuple(
            (n, p)
            for n, p in raw.named_parameters()
            if p.requires_grad and id(p) not in inactive_ids
        )
        if not expected_active_named:
            raise OptimizerCoverageError(
                "[train_joint_iql_batches] No trainable parameters remain active in model/optimizer."
            )
        local_identity = {
            "recipe": recipe,
            "verify_initial_anchor": verify_initial_anchor,
            "log_interval": log_interval,
            "source_data_sha256": stream_src_sha,
            "preprocess_recipe_sha256": stream_prep_sha,
            "data_sha256": stream_data_sha,
            "grp_sha256": getattr(stream_grp, "grp_sha256", None) if stream_grp is not None else None,
            "ruleset_sha256": getattr(stream_grp, "ruleset_sha256", None) if stream_grp is not None else None,
            "reward_weights": list(raw.backbone.reward_weights),
        }
        return local_identity, expected_active_named

    local_identity, expected_active_named = ddp_sync_local_call(
        _validate_local, is_ddp=is_dist, phase="iql_validate_training_identity"
    )
    if is_dist and world_size > 1:
        gathered_identities: list[Any] = [None] * world_size
        dist.all_gather_object(gathered_identities, local_identity)
        ref_id = gathered_identities[0]
        for peer_r in range(1, world_size):
            if gathered_identities[peer_r] != ref_id:
                raise ValueError(
                    f"DDP Joint IQL identity/recipe mismatch between rank 0 and rank {peer_r} (Fail-Closed)."
                )

    raw.sync_targets_ddp()

    is_amp = amp_dtype is not None and device.type == "cuda" and amp_dtype != torch.float32
    scaler = grad_scaler or GradScaler("cuda", enabled=(is_amp and amp_dtype == torch.float16))

    is_stream = hasattr(batches, "next_batch")
    start_step = 0
    cursor = 0
    stats_restored: dict[str, int] = {}
    saved_interval: list[float] = []
    stream_restored: list[Any] = []
    if resume_from is not None:
        resume_payload_obj: dict[str, Any] | None
        if isinstance(preloaded_resume_payload, list):
            resume_payload_obj = preloaded_resume_payload.pop() if preloaded_resume_payload else None
        else:
            resume_payload_obj = preloaded_resume_payload
        start_step, cursor = load_joint_iql_checkpoint(
            resume_from,
            raw,
            optimizer,
            expected_recipe=recipe,
            scheduler=scheduler,
            grad_scaler=scaler,
            map_location=device,
            stats_out=stats_restored,
            interval_out=saved_interval,
            stream_state_out=stream_restored,
            preloaded_payload=resume_payload_obj,
        )
        resume_payload_obj = None
        preloaded_resume_payload = None

        def _restore_stream_local() -> None:
            if is_stream:
                if not stream_restored:
                    raise ValueError(
                        "Joint IQL resume with StreamingIQLDataset requires stream_state "
                        "(stream_state_shards or stream_state_by_rank) in checkpoint (Fail-Closed)."
                    )
                batches.load_state_dict(stream_restored[0])
                stream_restored.clear()
            elif stream_restored:
                stream_restored.clear()
                raise ValueError(
                    "Joint IQL checkpoint contains StreamingIQLDataset state, but live batch source is non-streaming (Fail-Closed)."
                )

        ddp_sync_local_call(
            _restore_stream_local,
            is_ddp=(is_dist and world_size > 1),
            phase="iql_restore_stream_state",
        )

    runner = ddp_wrapped if ddp_wrapped is not None else module
    ddp_runner = isinstance(runner, DistributedDataParallel)
    orig_ddp_broadcast_buffers = getattr(runner, "broadcast_buffers", None)
    has_bn_buffers = any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in raw.modules())
    runner.train()

    can_gpu_fused_guard = (
        device.type == "cuda"
        and bool(optimizer.param_groups)
        and all(bool(g.get("fused", False)) for g in optimizer.param_groups)
        and bool(getattr(optimizer, "_step_supports_amp_scaling", False))
        and isinstance(optimizer, torch.optim.AdamW)
        and scheduler is None
    )
    one_f32 = torch.ones((), device=device, dtype=torch.float32)
    zero_f32 = torch.zeros((), device=device, dtype=torch.float32)
    zero_i64 = torch.zeros((), device=device, dtype=torch.int64)
    zero_b = torch.zeros((), device=device, dtype=torch.bool)
    one_b = torch.ones((), device=device, dtype=torch.bool)
    clip_f32 = torch.full((), float(max_grad_norm), device=device, dtype=torch.float32)

    start_optimizer_steps = int(stats_restored.get("optimizer_steps", 0))
    init_consec = int(stats_restored.get("consecutive_nonfinite_steps", 0))
    init_peak_consec = int(
        stats_restored.get("peak_consecutive_nonfinite_steps", init_consec)
    )
    optimizer_steps_t = torch.full(
        (), start_optimizer_steps, device=device, dtype=torch.int64
    )
    skipped_steps_t = torch.full(
        (), int(stats_restored.get("skipped_steps", 0)), device=device, dtype=torch.int64
    )
    nonfinite_loss_steps_t = torch.full(
        (), int(stats_restored.get("nonfinite_loss_steps", 0)), device=device, dtype=torch.int64
    )
    nonfinite_grad_steps_t = torch.full(
        (), int(stats_restored.get("nonfinite_grad_steps", 0)), device=device, dtype=torch.int64
    )
    consecutive_bad_t = torch.full((), init_consec, device=device, dtype=torch.int64)
    peak_consecutive_bad_t = torch.full(
        (), max(init_consec, init_peak_consec), device=device, dtype=torch.int64
    )
    fatal_steps_t = torch.zeros((), device=device, dtype=torch.int64)

    zero_stats_f64 = torch.zeros((23,), device=device, dtype=torch.float64)
    interval_stats = zero_stats_f64.clone()
    # A checkpoint stores the global partial interval. Count it only once.
    if saved_interval and rank == 0:
        interval_stats.copy_(interval_stats.new_tensor(saved_interval))
    global_interval: list[float] = []

    step = start_step
    anchor_pending = bool(stats_restored.get("anchor_pending", verify_initial_anchor and step == 0))
    last_metrics: dict[str, float] = {}
    last_stats: dict[str, int] = {
        "optimizer_steps": start_optimizer_steps,
        "skipped_steps": int(stats_restored.get("skipped_steps", 0)),
        "nonfinite_loss_steps": int(stats_restored.get("nonfinite_loss_steps", 0)),
        "nonfinite_grad_steps": int(stats_restored.get("nonfinite_grad_steps", 0)),
        "consecutive_nonfinite_steps": init_consec,
        "peak_consecutive_nonfinite_steps": max(init_consec, init_peak_consec),
    }
    last_flushed_step: int = start_step
    last_saved_ckpt_step: int | None = None
    empty_windows = int(stats_restored.get("empty_windows", 0))
    last_fatal_msg = ""
    last_fatal_exc: BaseException | None = None

    def _flush_metrics(stats_t: Tensor) -> tuple[dict[str, float], dict[str, int]]:
        nonlocal global_interval
        header_t = torch.stack(
            [
                optimizer_steps_t.double(),
                skipped_steps_t.double(),
                nonfinite_loss_steps_t.double(),
                nonfinite_grad_steps_t.double(),
                fatal_steps_t.double(),
                consecutive_bad_t.double(),
                peak_consecutive_bad_t.double(),
            ]
        )
        stats_dev = stats_t.detach().to(device=device, dtype=torch.float64)
        if is_dist and world_size > 1:
            if dist.get_backend() == "gloo":
                agg_cpu = stats_dev.to(device="cpu").clone()
                dist.all_reduce(agg_cpu, op=dist.ReduceOp.SUM)
                header_vals = header_t.cpu().tolist()
                agg_vals = agg_cpu.tolist()
            else:
                agg_dev = stats_dev.clone()
                dist.all_reduce(agg_dev, op=dist.ReduceOp.SUM)
                packed = torch.cat([header_t, agg_dev]).cpu().tolist()
                header_vals = packed[:7]
                agg_vals = packed[7:]
        else:
            packed = torch.cat([header_t, stats_dev]).cpu().tolist()
            header_vals = packed[:7]
            agg_vals = packed[7:]
        if int(round(header_vals[4])) > 0:
            msg = (
                last_fatal_msg
                or "Fatal autograd/disconnected-graph error synchronized across DDP ranks."
            )
            if last_fatal_exc is not None:
                raise RuntimeError(msg) from last_fatal_exc
            raise RuntimeError(msg)
        stats = {
            "optimizer_steps": int(round(header_vals[0])),
            "skipped_steps": int(round(header_vals[1])),
            "nonfinite_loss_steps": int(round(header_vals[2])),
            "nonfinite_grad_steps": int(round(header_vals[3])),
            "consecutive_nonfinite_steps": int(round(header_vals[5])),
            "peak_consecutive_nonfinite_steps": int(round(header_vals[6])),
        }
        if max_nonfinite_steps is not None and stats["skipped_steps"] > int(max_nonfinite_steps):
            raise RuntimeError(
                f"Exceeded max_nonfinite_steps={max_nonfinite_steps}: skipped={stats['skipped_steps']} "
                f"(nonfinite_loss={stats['nonfinite_loss_steps']}, "
                f"nonfinite_grad={stats['nonfinite_grad_steps']})."
            )
        if (
            max_consecutive_nonfinite_steps is not None
            and stats["peak_consecutive_nonfinite_steps"] > int(max_consecutive_nonfinite_steps)
        ):
            raise RuntimeError(
                f"Exceeded max_consecutive_nonfinite_steps={max_consecutive_nonfinite_steps}: "
                f"peak_consecutive={stats['peak_consecutive_nonfinite_steps']}, "
                f"current_consecutive={stats['consecutive_nonfinite_steps']} "
                f"(skipped={stats['skipped_steps']})."
            )
        global_interval = agg_vals
        metrics_f = _metrics_from_iql_step_stats(
            agg_vals,
            has_qr=(raw.quantile_q_head is not None),
            qr_cql_alpha=raw.quantile_cql_alpha,
            final_rank_weight=raw.final_rank_weight,
            mc_value_weight=raw.mc_value_weight,
            qr_loss_weight=raw.qr_loss_weight,
            kl_coef=raw.kl_coef,
            has_anchor=raw.bc_anchor_backbone is not None,
        )
        return metrics_f, stats

    tb_disabled = False
    policy_param_ids = {id(p) for p in raw.policy_head.parameters()}
    critic_param_ids = {
        id(p)
        for m in (raw.value_head, raw.q1_head, raw.q2_head)
        for p in m.parameters()
    }
    base_lr_group_idx = 0
    critic_lr_group_idx: int | None = None
    for g_idx, g in enumerate(optimizer.param_groups):
        g_ids = {id(p) for p in g["params"]}
        if g_ids & policy_param_ids:
            base_lr_group_idx = g_idx
        if critic_lr_group_idx is None and (g_ids & critic_param_ids):
            critic_lr_group_idx = g_idx

    def _emit_step_telemetry(
        metrics_f: dict[str, float], stats_d: dict[str, int], cur_step: int
    ) -> None:
        nonlocal tb_disabled
        if rank != 0:
            return
        lr = float(optimizer.param_groups[base_lr_group_idx]["lr"]) if optimizer.param_groups else 0.0
        critic_lr = (
            float(optimizer.param_groups[critic_lr_group_idx]["lr"])
            if critic_lr_group_idx is not None and optimizer.param_groups
            else lr
        )
        distinct_critic_lr = critic_lr_group_idx is not None and not math.isclose(
            critic_lr, lr, rel_tol=1e-9, abs_tol=0.0
        )
        if summary_writer is not None and not tb_disabled:
            try:
                for k, v in metrics_f.items():
                    if math.isfinite(float(v)):
                        summary_writer.add_scalar(f"{log_prefix}/{k}", float(v), int(cur_step))
                summary_writer.add_scalar(f"{log_prefix}/lr", lr, int(cur_step))
                if distinct_critic_lr:
                    summary_writer.add_scalar(f"{log_prefix}/critic_lr", critic_lr, int(cur_step))
                for k, v in stats_d.items():
                    summary_writer.add_scalar(f"{log_prefix}/{k}", float(v), int(cur_step))
            except Exception as exc:  # noqa: BLE001
                tb_disabled = True
                logging.warning(
                    "%s: Disabling Rank-0 TensorBoard logging after write error at step=%d: %s",
                    log_prefix,
                    int(cur_step),
                    exc,
                )
        critic_lr_str = f" critic_lr={critic_lr:.3e}" if distinct_critic_lr else ""
        logging.info(
            "%s step=%d loss=%.6f loss_v=%.6f loss_q=%.6f loss_pi=%.6f opt_steps=%d skipped=%d lr=%.3e%s "
            "num_transitions=%g num_choice_steps=%g interval_metrics=%s",
            log_prefix,
            int(cur_step),
            float(metrics_f.get("loss", 0.0)),
            float(metrics_f.get("loss_v", 0.0)),
            float(metrics_f.get("loss_q", 0.0)),
            float(metrics_f.get("loss_pi", 0.0)),
            int(stats_d.get("optimizer_steps", 0)),
            int(stats_d.get("skipped_steps", 0)),
            lr,
            critic_lr_str,
            metrics_f["num_transitions"],
            metrics_f["num_choice_steps"],
            metrics_f,
        )

    seq_len = len(batches) if (not is_stream and isinstance(batches, Sequence)) else None
    seq_cursor = cursor

    def _pull_microbatch() -> tuple[TensorDict | None, bool, bool, BaseException | None, bool]:
        """Pull next microbatch and signal ``(batch, is_definite_end, any_rank_ghost, local_exc, any_fatal)``."""
        nonlocal seq_cursor
        if is_stream:
            local_pull_exc: BaseException | None = None
            b: TensorDict | None = None
            try:
                b = batches.next_batch()
                if b is None and max_steps is not None and not (is_dist and world_size > 1):
                    batches.reset_pass()
                    b = batches.next_batch()
            except BaseException as exc:  # noqa: BLE001
                local_pull_exc = exc
                b = None
            if is_dist and world_size > 1:
                sync_dev = torch.device("cpu") if dist.get_backend() == "gloo" else device
                flags_t = torch.tensor(
                    [
                        1 if b is not None else 0,
                        1 if (b is None and local_pull_exc is None) else 0,
                        1 if local_pull_exc is not None else 0,
                    ],
                    device=sync_dev,
                    dtype=torch.int32,
                )
                dist.all_reduce(flags_t, op=dist.ReduceOp.MAX)
                if int(flags_t[2].item()) > 0:
                    return None, True, False, local_pull_exc, True
                if int(flags_t[0].item()) == 0:
                    # All ranks reached EOF for this pass.
                    if max_steps is None:
                        return None, True, False, None, False
                    # Synchronize pass reset across all ranks together so short shards never oversample.
                    try:
                        batches.reset_pass()
                        b = batches.next_batch()
                    except BaseException as exc:  # noqa: BLE001
                        local_pull_exc = exc
                        b = None
                    flags2_t = torch.tensor(
                        [
                            1 if b is not None else 0,
                            1 if (b is None and local_pull_exc is None) else 0,
                            1 if local_pull_exc is not None else 0,
                        ],
                        device=sync_dev,
                        dtype=torch.int32,
                    )
                    dist.all_reduce(flags2_t, op=dist.ReduceOp.MAX)
                    if int(flags2_t[2].item()) > 0:
                        return None, True, False, local_pull_exc, True
                    if int(flags2_t[0].item()) == 0:
                        return None, True, False, None, False
                    any_ghost_mb = int(flags2_t[1].item()) > 0
                else:
                    any_ghost_mb = int(flags_t[1].item()) > 0
                if b is None:
                    try:
                        b = batches.ghost_batch()
                    except BaseException as exc:  # noqa: BLE001
                        return None, False, any_ghost_mb, exc, False
                seq_cursor += 1
                return b, False, any_ghost_mb, None, False
            if local_pull_exc is not None:
                return None, True, False, local_pull_exc, True
            if b is None:
                return None, True, False, None, False
            seq_cursor += 1
            return b, False, False, None, False

        assert seq_len is not None
        if seq_cursor >= seq_len:
            if max_steps is None:
                return None, True, False, None, False
            seq_cursor = 0
            if seq_len == 0:
                return None, True, False, None, False
        try:
            b = batches[seq_cursor]
        except BaseException as exc:  # noqa: BLE001
            return None, True, False, exc, True
        seq_cursor += 1
        at_seq_end = max_steps is None and seq_cursor >= seq_len
        return b, at_seq_end, False, None, False

    body_exc: BaseException | None = None
    remote_fatal_msg: str | None = None
    close_exc: BaseException | None = None
    try:
        if ddp_runner and orig_ddp_broadcast_buffers and not has_bn_buffers:
            runner.broadcast_buffers = False
        while max_steps is None or step < max_steps:
            micro_group: list[TensorDict] = []
            reached_end = False
            step_pull_exc: BaseException | None = None
            step_pull_fatal = False
            for _ in range(int(grad_accum_steps)):
                b, mb_end, _mb_ghost, mb_exc, mb_fatal = _pull_microbatch()
                if mb_exc is not None and step_pull_exc is None:
                    step_pull_exc = mb_exc
                if mb_fatal:
                    step_pull_fatal = True
                    reached_end = True
                    break
                if b is None:
                    if mb_end:
                        reached_end = True
                    if mb_exc is None:
                        break
                    continue
                micro_group.append(b)
                if mb_end:
                    reached_end = True
                    break
            if is_stream:
                if step_pull_fatal:
                    if step_pull_exc is not None:
                        body_exc = step_pull_exc
                    else:
                        remote_fatal_msg = "Peer rank failed while reading IQL batch."
                    break
                if not micro_group and step_pull_exc is None:
                    break
                denom_overrides, any_ghost_fatal, _, _, _ = _sync_iql_microgroup_pull_and_denoms(
                    micro_group,
                    include_rank=raw.final_rank_weight > 0.0,
                    mask_overridden_skips=raw.mask_overridden_skips,
                    local_pull_fatal=(step_pull_exc is not None),
                    local_exhausted=False,
                    is_dist=is_dist,
                    world_size=world_size,
                    device=device,
                )
                if any_ghost_fatal:
                    if step_pull_exc is not None:
                        body_exc = step_pull_exc
                    else:
                        remote_fatal_msg = "Peer rank failed while building ghost IQL batch."
                    break
            else:
                if is_dist and world_size > 1:
                    assert seq_len is not None
                    local_exhausted = bool(max_steps is None and seq_cursor >= seq_len)
                    (
                        denom_overrides,
                        any_pull_fatal,
                        active_ranks,
                        all_exhausted,
                        micro_len_mismatch,
                    ) = _sync_iql_microgroup_pull_and_denoms(
                        micro_group,
                        include_rank=raw.final_rank_weight > 0.0,
                        mask_overridden_skips=raw.mask_overridden_skips,
                        local_pull_fatal=(step_pull_exc is not None),
                        local_exhausted=local_exhausted,
                        is_dist=True,
                        world_size=world_size,
                        device=device,
                    )
                    if any_pull_fatal:
                        if step_pull_exc is not None:
                            body_exc = step_pull_exc
                        else:
                            remote_fatal_msg = "Peer rank failed while reading IQL batch."
                        break
                    if active_ranks == 0:
                        break
                    if active_ranks != world_size or micro_len_mismatch:
                        body_exc = RuntimeError(
                            f"IQL DDP rank batch exhaustion mismatch: active_ranks={active_ranks} != world_size={world_size}, "
                            f"micro_len_mismatch={micro_len_mismatch}."
                        )
                        break
                    reached_end = bool(all_exhausted)
                else:
                    if step_pull_fatal:
                        assert step_pull_exc is not None
                        body_exc = step_pull_exc
                        break
                    if not micro_group:
                        break
                    denom_overrides = _compute_iql_microgroup_denoms(
                        micro_group,
                        include_rank=raw.final_rank_weight > 0.0,
                        mask_overridden_skips=raw.mask_overridden_skips,
                        is_dist=False,
                        world_size=1,
                        device=device,
                    )

            if denom_overrides is not None:
                w_trans = float(denom_overrides["trans_den"])
                w_choice = float(denom_overrides["choice_den"])
                w_rank = float(denom_overrides["rank_den"])
                w_q = float(denom_overrides["q_den"])
                w_kl = float(denom_overrides["kl_den"])
            else:
                w_trans, w_choice, w_rank, w_q, w_kl = _local_iql_microgroup_denoms(
                    micro_group,
                    include_rank=raw.final_rank_weight > 0.0,
                    mask_overridden_skips=raw.mask_overridden_skips,
                )
            empty_window = not (
                w_q > 0.0
                or w_choice > 0.0
                or (raw.kl_coef > 0.0 and raw.bc_anchor_backbone is not None and w_kl > 0.0)
                or (raw.final_rank_weight > 0.0 and raw.value_head.final_rank is not None and w_rank > 0.0)
                or (raw.mc_value_weight > 0.0 and raw.mc_value_head is not None and w_trans > 0.0)
            )
            optimizer.zero_grad(set_to_none=True)

            local_fatal = False
            skipped_forward = bool(last_fatal_msg)
            if empty_window and not skipped_forward:
                empty_windows += 1
                step += 1
                cursor = seq_cursor
            else:
                last_forward_armed_reducer = False
                backward_started_on_last_micro = False
                local_fatal_msg = last_fatal_msg
                local_fatal_exc: BaseException | None = None
                loss_bad = zero_b
                step_stats = zero_stats_f64
                # All microbatches share one beta. Count successful optimizer
                # updates only and keep the counter on device across AMP skips.
                awr_beta_scale = (
                    (optimizer_steps_t.float() / raw.awr_warmup_steps).clamp_max_(1.0)
                    if raw.awr_warmup_steps > 0
                    else 1.0
                )

                if skipped_forward:
                    local_fatal = True
                else:
                    for m_idx, batch_cpu in enumerate(micro_group):
                        try:
                            batch = batch_cpu.to(device=device, non_blocking=True)
                            is_last_micro = m_idx == len(micro_group) - 1
                            sync_ctx = (
                                runner.no_sync()
                                if (ddp_runner and not is_last_micro)
                                else contextlib.nullcontext()
                            )
                            with sync_ctx:
                                with torch.autocast(
                                    device_type=device.type,
                                    dtype=amp_dtype or torch.float32,
                                    enabled=bool(is_amp),
                                    cache_enabled=False,
                                ):
                                    out = runner(
                                        batch,
                                        amp_dtype=amp_dtype,
                                        denom_overrides=denom_overrides,
                                        ddp_world_size=world_size,
                                        return_metric_stats=True,
                                        awr_beta_scale=awr_beta_scale,
                                    )
                                if ddp_runner and is_last_micro:
                                    last_forward_armed_reducer = True
                                mb_stats = out["_metric_stats"]
                                if m_idx == 0:
                                    step_stats = mb_stats.clone()
                                else:
                                    step_stats.add_(mb_stats)
                                loss = out["loss"]
                                if loss_transform is not None:
                                    loss = loss_transform(loss, step)

                                if (
                                    not isinstance(loss, Tensor)
                                    or loss.numel() != 1
                                    or not loss.requires_grad
                                    or loss.grad_fn is None
                                ):
                                    local_fatal = True
                                    local_fatal_msg = (
                                        "Training loss has no autograd graph (requires_grad=False or grad_fn is None); "
                                        "aborting before backward/optimizer update."
                                    )
                                    break

                                reachable_ids, has_reentrant_ckpt = _collect_reachable_autograd_param_ids(loss)
                                opt_reach = any(id(p) in reachable_ids for _, p in expected_active_named)
                                if not opt_reach:
                                    local_fatal = True
                                    local_fatal_msg = (
                                        "Disconnected computation graph detected before backward: trainable parameters "
                                        "not connected to loss (<no optimizer parameters connected to loss>)."
                                    )
                                    break
                                if not has_reentrant_ckpt:
                                    pre_disc = [
                                        n for n, p in expected_active_named if id(p) not in reachable_ids
                                    ]
                                    if pre_disc:
                                        local_fatal = True
                                        local_fatal_msg = (
                                            "Disconnected computation graph detected before backward: trainable parameters "
                                            f"not connected to loss ({pre_disc[:8]}{'...' if len(pre_disc) > 8 else ''})."
                                        )
                                        break

                                loss_bad = loss_bad | (~torch.isfinite(loss.detach())).reshape(())
                                if ddp_runner and is_last_micro:
                                    backward_started_on_last_micro = True
                                scaler.scale(loss).backward()
                        except BaseException as exc:  # noqa: BLE001
                            if not (is_dist and world_size > 1) or backward_started_on_last_micro:
                                raise
                            local_fatal = True
                            local_fatal_exc = exc
                            local_fatal_msg = f"{type(exc).__name__}: {exc}"
                            break

                if local_fatal:
                    last_fatal_msg = local_fatal_msg
                    if last_fatal_exc is None and local_fatal_exc is not None:
                        last_fatal_exc = local_fatal_exc
                    optimizer.zero_grad(set_to_none=True)
                    if not (is_dist and world_size > 1):
                        _grad_scaler_reset_optimizer_state(scaler, optimizer)
                        if local_fatal_exc is not None:
                            raise RuntimeError(local_fatal_msg) from local_fatal_exc
                        raise RuntimeError(local_fatal_msg)
                    # Participate in DDP Reducer AllReduce cleanly via zero-grad dummy backward.
                    dummy_ddp_zero_loss(
                        runner, device, prepare_reducer=(ddp_runner and not last_forward_armed_reducer)
                    ).backward()
                    _ensure_grad_scaler_unscaled_for_ddp_fatal(scaler, optimizer, device)
                    loss_bad = zero_b
                    grad_bad = zero_b
                    grad_norm = zero_f32
                    params_with_grad: list[Tensor] = []
                else:
                    post_disc = [n for n, p in expected_active_named if p.grad is None]
                    if post_disc:
                        local_fatal = True
                        local_fatal_msg = (
                            "Disconnected computation graph after backward: trainable parameters received "
                            f"no gradients ({post_disc[:8]}{'...' if len(post_disc) > 8 else ''})."
                        )
                        last_fatal_msg = local_fatal_msg
                        optimizer.zero_grad(set_to_none=True)
                        if not (is_dist and world_size > 1):
                            _grad_scaler_reset_optimizer_state(scaler, optimizer)
                            raise RuntimeError(local_fatal_msg)
                        _ensure_grad_scaler_unscaled_for_ddp_fatal(scaler, optimizer, device)
                        loss_bad = zero_b
                        grad_bad = zero_b
                        grad_norm = zero_f32
                        params_with_grad = []
                    else:
                        if post_backward_hook is not None:
                            try:
                                post_backward_hook(runner, optimizer, step)
                            except BaseException as exc:  # noqa: BLE001
                                if not (is_dist and world_size > 1):
                                    raise
                                local_fatal = True
                                local_fatal_exc = exc
                                local_fatal_msg = f"{type(exc).__name__}: {exc}"
                                last_fatal_msg = local_fatal_msg
                                if last_fatal_exc is None:
                                    last_fatal_exc = exc
                                optimizer.zero_grad(set_to_none=True)
                                _ensure_grad_scaler_unscaled_for_ddp_fatal(scaler, optimizer, device)
                                loss_bad = zero_b
                                grad_bad = zero_b
                                grad_norm = zero_f32
                                params_with_grad = []
                        if not local_fatal:
                            if scaler.is_enabled():
                                scaler.unscale_(optimizer)

                            params_with_grad = []
                            grads: list[Tensor] = []
                            for group in optimizer.param_groups:
                                for p in group["params"]:
                                    if p.requires_grad and p.grad is not None:
                                        params_with_grad.append(p)
                                        grads.append(p.grad)

                            grad_norm, grad_bad = _compute_grad_norm_and_nonfinite(grads, device=device)
                            if scaler.is_enabled():
                                scaler_bad = _grad_scaler_detect_nonfinite(
                                    scaler, optimizer, device=device, zero_f32=zero_f32
                                )
                                grad_bad = grad_bad | scaler_bad

                fatal_any, loss_bad, grad_bad = sync_ddp_step_status(
                    one_b if local_fatal else zero_b,
                    loss_bad,
                    grad_bad,
                    is_dist=is_dist,
                    world_size=world_size,
                    device=device,
                )
                step_bad = loss_bad | grad_bad | fatal_any
                if anchor_pending and (denom_overrides is None or denom_overrides["choice_den"] > 0):
                    # Check the first informative global window before its update.
                    # The first microbatch (or a whole rank) may have only forced moves.
                    if not bool(fatal_any.item()):
                        initial, _ = _flush_metrics(step_stats)
                        if initial["num_choice_steps"] > 0:
                            kl = initial["anchor_kl"]
                            if rank == 0:
                                logging.info("initial transfer anchor_kl=%.8g", kl)
                            if not math.isfinite(kl) or abs(kl) > 1e-3:
                                raise ValueError(f"BC transfer failed initial anchor_kl check ({kl}).")
                            anchor_pending = False

                if not can_gpu_fused_guard:
                    fatal_host, bad_host = torch.stack([fatal_any, step_bad]).cpu().tolist()
                    if fatal_host:
                        optimizer.zero_grad(set_to_none=True)
                        _grad_scaler_reset_optimizer_state(scaler, optimizer)
                        suffix = (
                            " [propagated across DDP]"
                            if (is_dist and world_size > 1 and not local_fatal)
                            else ""
                        )
                        err_msg = (last_fatal_msg or "Fatal autograd/disconnected-graph error detected") + suffix
                        if last_fatal_exc is not None:
                            raise RuntimeError(err_msg) from last_fatal_exc
                        raise RuntimeError(err_msg)
                    if params_with_grad and max_grad_norm > 0.0:
                        safe_norm = torch.where(step_bad, clip_f32, grad_norm)
                        torch.nn.utils.clip_grads_with_norm_(
                            params_with_grad, float(max_grad_norm), safe_norm
                        )
                    if scaler.is_enabled():
                        _grad_scaler_inject_step_bad(scaler, optimizer, step_bad=step_bad, device=device)
                    if not bad_host:
                        if scaler.is_enabled():
                            _optimizer_step_with_grad_scaler(scaler, optimizer, one_f32=one_f32)
                            scaler.update()
                        else:
                            optimizer.step()
                        if scheduler is not None:
                            scheduler.step()
                        raw.update_targets()
                    elif scaler.is_enabled():
                        scaler.update()
                    count_bad = step_bad
                else:
                    fatal_steps_t.add_(fatal_any.to(dtype=torch.int64))
                    sticky_bad = step_bad | (fatal_steps_t > 0)
                    if params_with_grad and max_grad_norm > 0.0:
                        safe_norm = torch.where(sticky_bad, clip_f32, grad_norm)
                        torch.nn.utils.clip_grads_with_norm_(
                            params_with_grad, float(max_grad_norm), safe_norm
                        )
                    if scaler.is_enabled():
                        _grad_scaler_inject_step_bad(
                            scaler, optimizer, step_bad=sticky_bad, device=device
                        )
                        _optimizer_step_with_grad_scaler(scaler, optimizer, one_f32=one_f32)
                        scaler.update()
                    else:
                        found_inf_f32 = sticky_bad.to(dtype=torch.float32)
                        optimizer.grad_scale = one_f32  # type: ignore[attr-defined]
                        optimizer.found_inf = found_inf_f32  # type: ignore[attr-defined]
                        try:
                            optimizer.step()
                        finally:
                            if hasattr(optimizer, "grad_scale"):
                                del optimizer.grad_scale  # type: ignore[attr-defined]
                            if hasattr(optimizer, "found_inf"):
                                del optimizer.found_inf  # type: ignore[attr-defined]
                    raw.update_targets(valid=~sticky_bad)
                    count_bad = sticky_bad

                optimizer.zero_grad(set_to_none=True)

                step += 1
                cursor = seq_cursor
                interval_stats.add_(torch.where(count_bad, zero_stats_f64, step_stats))
                step_bad_i = count_bad.to(dtype=torch.int64)
                skipped_steps_t.add_(step_bad_i)
                optimizer_steps_t.add_(1 - step_bad_i)
                nonfinite_loss_steps_t.add_(loss_bad.to(dtype=torch.int64))
                nonfinite_grad_steps_t.add_(grad_bad.to(dtype=torch.int64))
                consecutive_bad_t.copy_(
                    torch.where(count_bad, consecutive_bad_t + 1, zero_i64)
                )
                peak_consecutive_bad_t.copy_(
                    torch.maximum(peak_consecutive_bad_t, consecutive_bad_t)
                )

            at_end = (max_steps is not None and step >= max_steps) or reached_end
            need_ckpt = ckpt_dir is not None and checkpoint_every > 0 and step % checkpoint_every == 0
            need_sync = (
                device.type == "cpu"
                or at_end
                or need_ckpt
                or (check_finite_interval > 0 and step % check_finite_interval == 0)
                or (log_interval > 0 and step % log_interval == 0)
            )
            if need_sync:
                # A numerical guard or snapshot must not truncate a log interval.
                last_metrics, last_stats = _flush_metrics(interval_stats)
                if at_end or (log_interval > 0 and step % log_interval == 0):
                    last_flushed_step = step
                    _emit_step_telemetry(last_metrics, last_stats, step)
                    interval_stats.zero_()
                    global_interval = []
            if need_ckpt:
                assert ckpt_dir is not None
                cur_stream_state = None
                stream_state_exc: BaseException | None = None
                if is_stream:
                    try:
                        cur_stream_state = batches.state_dict()
                    except BaseException as exc:  # noqa: BLE001
                        stream_state_exc = exc
                if is_dist and world_size > 1 and is_stream:
                    sync_dev = torch.device("cpu") if dist.get_backend() == "gloo" else device
                    st_flag = torch.tensor(
                        [1 if stream_state_exc is not None else 0],
                        device=sync_dev,
                        dtype=torch.int32,
                    )
                    dist.all_reduce(st_flag, op=dist.ReduceOp.MAX)
                    if int(st_flag.item()) > 0:
                        if stream_state_exc is not None:
                            body_exc = stream_state_exc
                        else:
                            remote_fatal_msg = (
                                "Peer rank failed while snapshotting streaming dataset state "
                                "before checkpoint."
                            )
                        break
                elif stream_state_exc is not None:
                    raise stream_state_exc
                save_joint_iql_checkpoint(
                    ckpt_dir,
                    raw,
                    optimizer,
                    step=step,
                    cursor=cursor,
                    recipe=recipe,
                    scheduler=scheduler,
                    grad_scaler=scaler,
                    numerical_stats={
                        **last_stats,
                        "anchor_pending": int(anchor_pending),
                        "empty_windows": int(empty_windows),
                    },
                    interval_totals=global_interval,
                    stream_state=cur_stream_state,
                    export_actor=(
                        not require_optimizer_progress
                        or last_stats["optimizer_steps"] > 0
                    ),
                )
                cur_stream_state = None
                last_saved_ckpt_step = step
            if reached_end and max_steps is None:
                break
        if (
            body_exc is None
            and remote_fatal_msg is None
            and last_flushed_step != step
        ):
            last_metrics, last_stats = _flush_metrics(interval_stats)
            last_flushed_step = step
            _emit_step_telemetry(last_metrics, last_stats, step)
    except BaseException as exc:  # noqa: BLE001
        body_exc = exc
    finally:
        if ddp_runner and orig_ddp_broadcast_buffers is not None:
            runner.broadcast_buffers = orig_ddp_broadcast_buffers
        if is_stream and hasattr(batches, "_stop_prefetcher"):
            try:
                batches._stop_prefetcher(rollback_queued=True, raise_worker_error=True)
            except BaseException as exc:  # noqa: BLE001
                close_exc = exc

    finalize_ddp_phase_errors(
        local_primary_exc=body_exc,
        local_close_exc=close_exc,
        remote_fatal_msg=remote_fatal_msg,
        is_dist=is_dist,
        rank=rank,
        world_size=world_size,
        device=device,
        phase="iql_train",
    )

    had_training_work = (max_steps is None) or (start_step < int(max_steps))
    if require_optimizer_progress and had_training_work:
        delta_opt_steps = int(last_stats["optimizer_steps"]) - start_optimizer_steps
        if delta_opt_steps <= 0:
            raise RuntimeError(
                "Joint IQL completed with zero effective optimizer updates "
                f"(delta_optimizer_steps=0, step={start_step}->{step}, "
                f"skipped_steps={last_stats['skipped_steps']}, "
                f"nonfinite_loss={last_stats['nonfinite_loss_steps']}, "
                f"nonfinite_grad={last_stats['nonfinite_grad_steps']}). "
                "Check dataset size, drop_last, and numerical stability."
            )

    return {
        "step": step,
        "last_flushed_step": last_flushed_step,
        "last_saved_ckpt_step": last_saved_ckpt_step,
        "anchor_pending": anchor_pending,
        "empty_windows": empty_windows,
        "optimizer_steps": last_stats["optimizer_steps"],
        "skipped_steps": last_stats["skipped_steps"],
        "nonfinite_loss_steps": last_stats["nonfinite_loss_steps"],
        "nonfinite_grad_steps": last_stats["nonfinite_grad_steps"],
        "consecutive_nonfinite_steps": last_stats["consecutive_nonfinite_steps"],
        "peak_consecutive_nonfinite_steps": last_stats["peak_consecutive_nonfinite_steps"],
        "cursor": cursor,
        "metrics": last_metrics,
    }


__all__ = [
    "attach_structured_v2_transition_features",
    "build_joint_iql_optimizer",
    "build_joint_iql_recipe",
    "derive_next_structured_v2_batch",
    "expected_inactive_iql_param_ids",
    "load_joint_iql_checkpoint",
    "peek_joint_iql_checkpoint_anchor_reward_weights",
    "save_joint_iql_checkpoint",
    "train_joint_iql_batches",
]
