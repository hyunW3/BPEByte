# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

from copy import deepcopy
import gc
import logging
import os
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from timeit import default_timer as timer
from typing import Any, Dict, List, Optional

import numpy as np
from omegaconf import OmegaConf
import torch
import torch.distributed
import torch.nn.functional as F
import xformers.profiler
# B200/Blackwell (sm_100): xformers 0.0.30 ships flash-attn3 only with sm_90 kernels,
# so disable FA3 and let xformers fall back to flash2/cutlass which work on sm_100.
from xformers.ops.fmha.dispatch import _set_use_fa3 as _xfmr_set_use_fa3
_xfmr_set_use_fa3(False)
from torch.optim import lr_scheduler
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed._tensor import DTensor

from lingua.args import dataclass_from_dict, dump_config, flatten_dict
from lingua.checkpoint import CheckpointArgs, CheckpointManager, load_from_checkpoint
from apps.aunet.data.data import (
    DataArgs,
    PackTokensState,
    build_dataloader_from_args,
    init_dataloader_state_from_args,
)
from lingua.distributed import (
    DistributedArgs,
    EnvironmentArgs,
    init_signal_handler,
    dist_mean_dict,
    get_device_mesh,
    get_is_master,
    get_world_size,
    parallelize_model,
    setup_env,
    setup_torch_distributed,
    clean_env,
    requeue_slurm_job,
    check_model_value_range,
)
from lingua.eval_milestones import is_milestone
from lingua.logger import init_logger
from lingua.metrics import (
    GPUMemoryMonitor,
    LoggingArgs,
    MetricLogger,
    get_num_params,
)
from lingua.optim import OptimArgs, build_optimizer
from lingua.profiling import ProfilerArgs, maybe_run_profiler
from lingua.tokenizer import build_tokenizer
from apps.aunet.hierarchical import (
    HierarchicalArgs,
    HierarchicalTransformer,
    build_fsdp_grouping_plan,
    get_no_recompute_ops,
)
from lingua.probe import AutoProbeD
from lingua.stool import StoolArgs, launch_job

import wandb

logger = logging.getLogger()


@dataclass
class TrainArgs:
    name: str = "lingua"
    dump_dir: str = ""

    seed: int = 42

    # Number of gradient accumulation steps
    # Total batch size is batch_size*grad_acc_steps
    grad_acc_steps: int = 1

    gc_collect_freq: int = 1000
    probe_freq: Optional[int] = None

    # Nb optimizer steps to take
    steps: int = 1000

    data: DataArgs = field(default_factory=DataArgs)
    optim: OptimArgs = field(default_factory=OptimArgs)
    model: HierarchicalArgs = field(default_factory=HierarchicalArgs)
    distributed: DistributedArgs = field(default_factory=DistributedArgs)
    env: EnvironmentArgs = field(default_factory=EnvironmentArgs)

    checkpoint: CheckpointArgs = field(default_factory=CheckpointArgs)
    profiling: ProfilerArgs = field(default_factory=ProfilerArgs)
    logging: LoggingArgs = field(default_factory=LoggingArgs)

    # If set to None, eval is run locally otherwise it launches a new job with the given number of gpus
    async_eval_gpus: Optional[int] = None
    eval: Optional[Any] = None

    # Fractions of `steps` at which to run a (blocking, in-process) downstream eval
    # (e.g. HellaSwag/ARC-E acc_norm). E.g. [0.3, 0.6, 0.9, 1.0]. None disables.
    # Requires async_eval_gpus=None so eval runs locally on the training GPUs.
    eval_milestones: Optional[List[float]] = None


@dataclass
class TrainState(Stateful):
    step: int  # Nb of steps taken by the optimizer
    acc_step: int  # Nb of accumulation steps done since last optimizer step
    scheduler: lr_scheduler.LambdaLR
    data_loader_state: PackTokensState

    def state_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "acc_step": self.acc_step,
            "data_loader_state": self.data_loader_state,
            "scheduler": self.scheduler.state_dict(),
        }

    def load_state_dict(self, state_dict):
        self.step = state_dict["step"]
        self.acc_step = state_dict["acc_step"]
        self.data_loader_state = PackTokensState(**state_dict["data_loader_state"])
        self.scheduler.load_state_dict(state_dict["scheduler"])


def validate_train_args(args: TrainArgs, output_size: int):
    if args.model.vocab_size < 0:
        logger.info(f"Setting model output size to {output_size}")
        args.model.vocab_size = output_size
    assert (
        args.model.vocab_size == output_size
    ), "Vocab size should be the same as output size"

    assert args.dump_dir, "Dump dir not set"

    if args.checkpoint.path is None:
        logger.info(f"Setting checkpoint path to {str(Path(args.dump_dir) / 'checkpoints')}")
        args.checkpoint.path = str(Path(args.dump_dir) / "checkpoints")

    for source in args.data.sources:
        data_path = os.path.join(args.data.root_dir, source)
        assert os.path.exists(data_path), f"{data_path} doesn't exist"

    if (
        args.distributed.dp_replicate
        * args.distributed.dp_shard
        * args.distributed.tp_size
        != get_world_size()
    ):
        assert get_world_size() % args.distributed.dp_shard == 0
        args.distributed.dp_replicate = get_world_size() // args.distributed.dp_shard

        assert args.distributed.dp_replicate % args.distributed.tp_size == 0
        args.distributed.dp_replicate = (
            args.distributed.dp_replicate // args.distributed.tp_size
        )

        logger.warning(
            f"Setting Data Parallel size to {args.distributed.dp_replicate * args.distributed.dp_shard}"
        )
        assert (
            args.distributed.dp_replicate
            * args.distributed.dp_shard
            * args.distributed.tp_size
            == get_world_size()
        )

        if args.distributed.fsdp_type == "no_shard":
            assert (
                args.distributed.dp_shard == 1
                and args.distributed.dp_replicate == get_world_size()
            )

    if args.model.max_seqlens[0] < 0:
        args.model.max_seqlens[0] = args.data.seq_len

    # patch_read_delay: None and 0 are behaviorally identical (use site guards with
    # `if self.patch_read_delay:`); normalize None -> 0 so dumped configs are consistent.
    if getattr(args.model, "patch_read_delay", 0) is None:
        args.model.patch_read_delay = 0

    if args.distributed.tp_size > 1:
        logger.warning(
            "Tensor parallelism has not been tested for a while, use at your own risk"
        )

    assert (
        args.probe_freq != args.profiling.mem_steps
    ), "Don't profile during probe step"
    assert (
        args.probe_freq != args.profiling.profile_steps
    ), "Don't profile during probe step"

    if args.logging.wandb is not None:
        args.logging.wandb.name = args.name

    if args.probe_freq is not None:
        assert (
            args.distributed.tp_size == 1
        ), "Probing not supported with tensor parallelism"
        assert (
            args.distributed.selective_activation_checkpointing is False
        ), "Probing not supported with selective activation checkpointing"


preemption_flag = dict(flag=False)


def set_preemption_flag(signum, frame):
    logger.warning("Signal handler called with signal " + str(signum))
    logger.warning("Preemption ! checkpointing asap and exiting.")
    preemption_flag["flag"] = True


def every_n_steps(train_state, freq, acc_step=None, acc_freq=None):
    test = train_state.step % freq == 0
    if acc_step is not None:
        test = test and (train_state.acc_step == acc_step)
    elif acc_freq is not None:
        test = test and ((train_state.acc_step % acc_freq) == 0)
    return test


def format_list(l):
    return ", ".join(f"{round(e, 4):>7}" for e in l)


def train(args: TrainArgs):
    with ExitStack() as context_stack:
        tokenizer = build_tokenizer(args.data.tokenizer.name, args.data.tokenizer.path)
        validate_train_args(
            args,
            tokenizer.n_words,
        )
        if get_is_master():
            os.makedirs(args.dump_dir, exist_ok=True)
            dump_config(args, Path(args.dump_dir) / "config.yaml")
            from lingua.provenance import record_provenance
            record_provenance(args.dump_dir)  # git HEAD + dirty flag + uncommitted diff -> provenance.json
        init_logger(Path(args.dump_dir) / "train.log")
        init_signal_handler(set_preemption_flag)  # For handling preemption signals.
        setup_env(args.env)
        setup_torch_distributed(args.distributed)
        world_mesh = get_device_mesh(args.distributed)
        logger.info(f"Starting job: {args.name}")

        # build dataloader
        # need dp world size and rank
        dp_mesh = world_mesh["dp_replicate"]
        dp_degree = dp_mesh.size()
        dp_rank = dp_mesh.get_local_rank()
        if args.distributed.dp_shard > 1:
            dp_rank = dp_rank * world_mesh["dp_shard"].size() + world_mesh["dp_shard"].get_local_rank()
            dp_degree *= world_mesh["dp_shard"].size()

        logger.info(f"Running on dp rank : {dp_rank}")
        logger.info(f"Running on dp size : {dp_degree}")

        torch.manual_seed(args.seed)
        logger.info("Building model")

        # Initializing Model in meta device allows us to initialize models much bigger than 1 gpu's memory
        with torch.device("meta"):
            model = HierarchicalTransformer(args.model)
        logger.info("Model is built !")

        model_param_count = get_num_params(model)

        model = parallelize_model(
            model,
            world_mesh,
            args.model,
            args.distributed,
            fsdp_grouping_plan=build_fsdp_grouping_plan(args.model),
            tp_parallelize=None,
            no_recompute_ops=get_no_recompute_ops(),
        )

        # Once we shard the model on different gpus we can actually initialize the model
        # First we create empty tensors of the correct shapes
        model = model.to_empty(device="cuda")
        # Then we init the model. Please make sure this function initializes *ALL* parameters
        # and buffers, otherwise you will have random values in the unitialized tensors
        # which will silently fail (give nan gradients for example)

        if args.checkpoint.init_ckpt_path:
            logger.info(f"Loading initial model from {args.checkpoint.init_ckpt_path}")
            load_from_checkpoint(args.checkpoint.init_ckpt_path, model, model_key="model") # Put model_key="" if its directly the model checkpoint
            # RoPe buffers may not be in the loaded state_dict. The flat Llama model exposes
            # `rope_embeddings`; the hierarchical AU-Net model computes RoPe per-block (non-persistent
            # buffers created at construction), so it has no top-level `rope_embeddings` -> guard it.
            if hasattr(model, "rope_embeddings"):
                model.rope_embeddings.reset_parameters() # For RoPe initialization since it's a buffer it might not be loaded
        else:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(args.model.seed)
                model.init_weights()
        check_model_value_range(model, range=10.0, std=1.0)

        # log model size

        logger.info(f"Model size: {model_param_count:,} total parameters")

        # Option A entropy patching: load the (frozen) byte-LM entropy model on this GPU so the
        # per-byte boundaries are computed batched in the train step (regex.entropy_gpu), not per-seq
        # in the forked CPU data workers. No grad; boundaries are a discrete input like the trie masks.
        _entropy_em = None
        _entropy_rule = _entropy_theta = None
        _entropy_level_mask_gpu = None
        _rx = args.data.regex
        if getattr(_rx, "bpe_online_mode", None) == "entropy" and getattr(_rx, "entropy_gpu", False):
            from apps.aunet.data.entropy_patch import EntropyModel, entropy_level_mask_gpu
            assert _rx.entropy_model_path, "entropy_gpu needs regex.entropy_model_path"
            # entropy_level_mask_gpu does a single [BOS]+seq forward and does NOT reset the LM context
            # at '\n'. The eval/data CPU path (EntropyModel.entropies) DOES when entropy_newline_reset
            # is set, so enabling both would make train boundaries != eval boundaries. Fail fast until
            # the GPU path implements per-newline segmentation.
            assert not getattr(_rx, "entropy_newline_reset", False), (
                "entropy_gpu does not yet implement newline_reset; train(GPU) would diverge from "
                "eval(CPU). Use entropy_gpu=false (CPU boundaries) for newline_reset configs, or "
                "precompute boundaries into REGEX_SEG_CACHE."
            )
            _entropy_dtype = getattr(_rx, "entropy_dtype", "fp16")
            _entropy_em = EntropyModel(_rx.entropy_model_path, device="cuda", dtype=_entropy_dtype)
            _entropy_rule, _entropy_theta = _rx.entropy_rule, float(_rx.entropy_theta)
            _entropy_level_mask_gpu = entropy_level_mask_gpu
            logger.info(f"entropy_gpu ON: entropy model on cuda ({_entropy_dtype}), rule={_entropy_rule} "
                        f"theta={_entropy_theta} (boundaries computed batched in the train step)")

        gpu_memory_monitor = GPUMemoryMonitor("cuda")
        logger.info(
            f"GPU capacity: {gpu_memory_monitor.device_name} ({gpu_memory_monitor.device_index}) "
            f"with {gpu_memory_monitor.device_capacity_gib:.2f}GiB memory"
        )
        logger.info(f"GPU memory usage: {gpu_memory_monitor}")

        # build optimizer after apply parallelisms to the model
        optimizer, scheduler = build_optimizer(model, args.optim, args.steps)
        data_loader_state = init_dataloader_state_from_args(
            args.data, dp_rank, dp_degree
        )

        train_state = TrainState(
            step=0,
            acc_step=0,
            data_loader_state=data_loader_state,
            scheduler=scheduler,
        )

        checkpoint = CheckpointManager.instantiate_and_make_dir(args.checkpoint)
        checkpoint.load(model, optimizer, train_state, world_mesh)
        train_state.data_loader_state['regex'] = args.data.regex # Might be better to move this not in Prefetch state but in plain args in some function of build dataloader
        # Either load from latest checkpoint or start from scratch
        if args.probe_freq is not None:
            if get_is_master():
                os.makedirs(Path(args.dump_dir) / "probe", exist_ok=True)
            torch.distributed.barrier()
            probe = AutoProbeD(
                model,
                (
                    Path(args.dump_dir) / "probe" / f"probe.{dp_rank}.jsonl"
                    if (dp_rank % 128 == 0)
                    else None
                ),
            )

        gc.disable()

        # train loop
        model.train()
        metric_logger = context_stack.enter_context(
            MetricLogger(Path(args.dump_dir) / "metrics.jsonl", args)
        )
        data_loader = context_stack.enter_context(
            build_dataloader_from_args(
                args.data,
                state=train_state.data_loader_state,
            )
        )
        torch_profiler = context_stack.enter_context(
            maybe_run_profiler(args.dump_dir, model, args.profiling)
        )

        nwords_since_last_log = 0
        time_last_log = timer()
        gc.collect()
        saved = False  # guard: bound even if the loop never hits a checkpoint interval (short runs)
        while train_state.step < args.steps:
            # We constrain train_state.acc_step to be in range 0 to args.grad_acc_steps - 1
            train_state.acc_step += 1
            train_state.acc_step = train_state.acc_step % args.grad_acc_steps

            # get batch
            curr_lr = float(optimizer.param_groups[0]["lr"])
            data_load_start = timer()
            
            loaded = next(data_loader)
            _track_decode_bpb = getattr(args.data.regex, "track_decode_bpb", False)
            batch_region = None
            if len(loaded) == 4:
                # 3rd view is EITHER the committed-patch index (delayed-mask training) OR the hybrid
                # decode-region indicator (opt-in decode-part BPB tracking) — the two are mutually
                # exclusive by config, disambiguated here by args.data.regex.track_decode_bpb.
                batch, batch_level_mask, batch_extra, train_state.data_loader_state = loaded
                if _track_decode_bpb:
                    batch_committed = None
                    batch_region = batch_extra
                else:
                    batch_committed = batch_extra
            else:
                batch, batch_level_mask, train_state.data_loader_state = loaded
                batch_committed = None
            batch = torch.tensor(
                batch,
                dtype=torch.long,
            )
            batch_level_mask = torch.tensor(
                batch_level_mask,
                dtype=torch.long,
            )

            if every_n_steps(train_state, args.gc_collect_freq, acc_step=0):
                logger.info("garbage collection")
                # we do garbage collection manually otherwise different processes
                # run the GC at different times so they slow down the whole pipeline
                gc.collect()

            input_ids = batch[:, :, 0].cuda()
            # Multi-byte prediction: with model.n_future = k the model has k heads and needs
            # targets t+1..t+k, i.e. views 1..k (data.n_views must be k+1). k=1 keeps the
            # original [bsz, seqlen] label shape exactly, so nothing changes for existing runs.
            _nf = int(getattr(args.model, "n_future", 1))
            if _nf > 1:
                assert batch.shape[2] >= _nf + 1, (
                    f"n_future={_nf} needs data.n_views>={_nf+1}, got {batch.shape[2]}")
                labels = batch[:, :, 1:1 + _nf].cuda()
            else:
                labels = batch[:, :, 1].cuda()
            level_mask = batch_level_mask[:, :, 0].cuda()
            labels_level_mask = batch_level_mask[:, :, 1].cuda()
            # Option A entropy patching: dataloader emitted a placeholder mask; compute the real
            # patch-start boundaries here with a batched GPU forward of the entropy model (validated
            # to match the CPU/eval path bit-for-bit, entropy_patch._gpu_cpu_parity). labels mask =
            # input mask shifted by 1 (labels[t]=input[t+1]); lambda_level=0 so it is unused in loss.
            if _entropy_em is not None:
                level_mask = _entropy_level_mask_gpu(_entropy_em, input_ids, _entropy_rule, _entropy_theta)
                labels_level_mask = torch.zeros_like(level_mask)
                labels_level_mask[:, :-1] = level_mask[:, 1:]
            committed_patch_idx = None
            if batch_committed is not None:
                # view-0 aligns with input_ids (view-1 is the +1-shifted target, unused here).
                committed_patch_idx = torch.tensor(batch_committed, dtype=torch.long)[:, :, 0].cuda()
            labels_region_mask = None
            if batch_region is not None:
                # view-1 is the +1-shifted target, so it marks whether the *predicted* byte at each
                # position is in the hybrid decode region — the correct alignment for the CE labels.
                labels_region_mask = torch.tensor(batch_region, dtype=torch.long)[:, :, 1].cuda()
            
            data_load_time = round(timer() - data_load_start, 4)
            nwords_since_last_log += input_ids.numel()

            # labels is [bsz, seqlen] for n_future=1 and [bsz, seqlen, k] for k>1;
            # take the leading two dims either way.
            bsz, seqlen = labels.shape[0], labels.shape[1]

            # forward
            start_timer = torch.cuda.Event(enable_timing=True)
            end_timer = torch.cuda.Event(enable_timing=True)
            start_timer.record()

            # This is an automatic probe that will compute statistics
            # of all linears' inputs, weights and outputs
            # along with attention logits and entropy
            # both in forward and backward pass
            if (args.probe_freq is not None) and every_n_steps(
                train_state, args.probe_freq, acc_step=1 % args.grad_acc_steps
            ):
                # Here we do a fake forward and backward pass on a smaller
                # batch size to avoid OOM
                # This assumes the model has no stateful layers (batch norm..)
                assert (
                    next(model.parameters()).grad is None
                ), "Can't probe model if grads are not reset"

                with probe:
                    probe.metadata = {
                        "it": train_state.step,
                        "global_step": train_state.step,
                        "loop": "lingua",
                    }
                    # Non compiled model uses roughly 2x memory in our exps
                    # So we divide bsz by 2 or seqlen by 2
                    probe_bsz = max(1, bsz // 2)
                    probe_seq = seqlen if (bsz // 2 >= 1) else (seqlen // 2)
                    probe_loss, mask_loss, _, _ = model(
                        input_ids[:probe_bsz, :probe_seq],
                        level_mask[:probe_bsz, :probe_seq],
                        labels[:probe_bsz, :probe_seq],
                        labels_level_mask[:probe_bsz, :probe_seq],
                        committed_patch_idx=(
                            committed_patch_idx[:probe_bsz, :probe_seq]
                            if committed_patch_idx is not None else None
                        ),
                    )
                    if mask_loss is not None:
                        (probe_loss + args.model.lambda_level*mask_loss).backward()
                    else:
                        probe_loss.backward()
                    # We zero grads to cancel this fake step
                    optimizer.zero_grad()

                assert (
                    next(model.parameters()).grad is None
                ), "Probe model shouldn't have grads at this point"
            
            ce_loss, mask_loss, nb_toks, decode_ce = model(input_ids, level_mask, labels, labels_level_mask,committed_patch_idx=committed_patch_idx, labels_region_mask=labels_region_mask)

            loss = ce_loss
            if mask_loss is not None:
                loss += args.model.lambda_level * mask_loss

            if args.grad_acc_steps > 1:
                model.set_requires_gradient_sync(train_state.acc_step == 0)

            # We scale loss with grad_acc_steps so the gradient is the same
            # regardless of grad_acc_steps
            loss = loss / args.grad_acc_steps
            # backward on scaled loss to create scaled gradients
            loss.backward()
            # For logging we undo that scaling
            loss = loss.detach() * args.grad_acc_steps

            # optimizer step
            grad_norm = -1.0
            if train_state.acc_step == 0:
                # Fully manual DTensor-safe clip: torch 2.7.0 + FSDP2's DTensor
                # `full_tensor()`/`redistribute` call into functional all_reduce that
                # fails `get_group_info` lookup in this env (cu128 build).
                # Bypass by extracting local tensors and doing one explicit all_reduce.
                _grads = [p.grad for p in model.parameters() if p.grad is not None]
                _local_sumsq = torch.zeros((), device=_grads[0].device, dtype=torch.float32)
                for _g in _grads:
                    _gl = _g.to_local() if isinstance(_g, DTensor) else _g
                    _local_sumsq += _gl.detach().float().pow(2).sum()
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(
                        _local_sumsq, op=torch.distributed.ReduceOp.SUM
                    )
                total_norm = _local_sumsq.sqrt()
                clip_coef = torch.clamp(
                    args.optim.clip / (total_norm + 1e-6), max=1.0
                )
                for _g in _grads:
                    _gl = _g.to_local() if isinstance(_g, DTensor) else _g
                    _gl.mul_(clip_coef.to(_gl.dtype))
                grad_norm = total_norm.item()

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                train_state.step += 1

            # updates the scale for next iteration
            # training iteration complete
            end_timer.record()

            torch.cuda.synchronize()

            curr_iter_time = round(start_timer.elapsed_time(end_timer) * 1e-3, 4)

            # if profiler is active
            if torch_profiler:
                xformers.profiler.step()

            # log metrics
            if every_n_steps(
                train_state,
                args.logging.freq,
                acc_step=None if args.logging.acc_freq else 0,
                acc_freq=args.logging.acc_freq,
            ):
                time_delta = timer() - time_last_log
                wps = nwords_since_last_log / (time_delta * args.distributed.tp_size)

                gpu_mem_stats = gpu_memory_monitor.get_peak_stats()

                total_acc_steps = (
                    args.grad_acc_steps * train_state.step + train_state.acc_step
                )
                tokens_per_gpu = (
                    total_acc_steps * args.data.batch_size * args.data.seq_len
                )
                total_tokens = dp_degree * tokens_per_gpu
                # This is an estimate and the correct values may change
                # if you change the architecture
                # Use xformer's analyze profile trace to get actual measurement
                FLOPS = wps * model.flops_per_token()
                metrics = flatten_dict(
                    {
                        "global_step": train_state.step,
                        "acc_step": train_state.acc_step,
                        "speed": {
                            "wps": wps,
                            "FLOPS": FLOPS,
                            "curr_iter_time": curr_iter_time,
                            "data_load_time": data_load_time,
                        },
                        "optim": {
                            "grad_norm": grad_norm,
                            "lr": curr_lr,
                            "total_tokens": total_tokens,
                        },
                        "memory": gpu_mem_stats._asdict(),
                    },
                    sep="/",
                )

                to_sync = {}
                to_sync[f"loss/out"] = loss.item()
                to_sync[f"ce/out"] = ce_loss.item()
                if mask_loss is not None:
                    to_sync[f"mask_loss/out"] = mask_loss.item()
                if decode_ce is not None:
                    # Leak-free decode-part BPB: per-byte CE over the hybrid decode region only,
                    # converted to bits/byte. Full-sequence loss/out stays the primary metric.
                    _dce = decode_ce.item()
                    to_sync[f"loss/decode"] = _dce
                    to_sync[f"bpb/decode"] = _dce / float(np.log(2))

                for i in range(len(nb_toks)):
                    nb_toks[i] = nb_toks[i].item()
                    metrics[f"nb_toks/enc_{i}"] = nb_toks[i]

                metrics.update(dist_mean_dict(to_sync))

                if get_is_master():
                    metric_logger.log(metrics)

                gpu_memory_monitor.reset_peak_stats()
                nwords_since_last_log = 0
                time_last_log = timer()
                logger.info(
                    f"step: {train_state.step}"
                    f"  acc: {train_state.acc_step}"
                    f"  loss: {round(loss.item(),4):>7}"
                    f"  nbtoks: {format_list(nb_toks)}"
                    f"  grad: {grad_norm:.2e}"
                    f"  flops: {FLOPS:.2e}"
                    f"  wps: {wps:.2e}"
                    f"  iter: {curr_iter_time:>7}"
                    f"  data: {data_load_time:>5}"
                    f"  lr: {curr_lr:.2e}"
                    f"  mem: {gpu_mem_stats.max_active_pct:.0f}%"
                    f"  pow: {gpu_mem_stats.power_draw/1000} W"
                )

            # Blocking downstream-eval milestone (e.g. 30/60/90/100% of steps), shared
            # across all model apps via lingua.eval_milestones. Gated on acc_step==0 so
            # it fires once per optimizer step.
            milestone_hit = (
                train_state.acc_step == 0
                and is_milestone(train_state.step, args.steps, args.eval_milestones)
            )

            saved = False
            if (
                every_n_steps(train_state, args.checkpoint.dump.every, acc_step=0)
                or every_n_steps(train_state, args.checkpoint.eval.every, acc_step=0)
                or milestone_hit
            ):
                saved = checkpoint.save(
                    model,
                    optimizer,
                    train_state,
                    args,
                    device_mesh=world_mesh,
                )

            if args.eval is not None and (every_n_steps(
                train_state, args.checkpoint.eval.every, acc_step=0
            ) or every_n_steps(train_state, args.steps, acc_step=0) or milestone_hit):
                from apps.aunet.eval import (
                    launch_eval,
                    EVAL_FOLDER_NAME,
                    EvalArgs,
                )

                eval_args = dataclass_from_dict(EvalArgs, args.eval)

                eval_args.global_step = train_state.step
                eval_args.ckpt_dir = str(checkpoint.existing_saves[-1])
                eval_args.dump_dir = str(
                    os.path.join(
                        args.dump_dir,
                        "evals",
                        EVAL_FOLDER_NAME.format(train_state.step),
                    )
                )
                eval_args.metric_log_dir = args.dump_dir
                if args.async_eval_gpus is None:
                    launch_eval(eval_args)
                elif get_is_master():
                    if wandb.run is not None and args.logging.wandb is not None:
                        eval_args.wandb = deepcopy(args.logging.wandb)
                    assert args.async_eval_gpus > 0
                    logger.info(f"Launching evals on {args.async_eval_gpus} gpus")
                    with clean_env():
                        launch_job(
                            StoolArgs(
                                asdict(eval_args),
                                script="apps.aunet.eval",
                                copy_code=False,
                                nodes=args.async_eval_gpus // 8,
                                qos="lowest",
                            )
                        )

            if preemption_flag["flag"]:
                if not saved:
                    checkpoint.save(
                        model,
                        optimizer,
                        train_state,
                        args,
                        device_mesh=world_mesh,
                    )
                requeue_slurm_job()
                sys.exit(0)

    if not saved:
        checkpoint.save(
            model,
            optimizer,
            train_state,
            args,
            device_mesh=world_mesh,
        )
    gc.collect()


def main():
    """
    The command line interface here uses OmegaConf https://omegaconf.readthedocs.io/en/2.3_branch/usage.html#from-command-line-arguments
    This accepts arguments as a dot list
    So if the dataclass looks like

    @dataclass
    class DummyArgs:
        name: str
        model: HierarchicalTransformer

    @dataclass
    class HierarchicalArgs:
        dim: int

    Then you can pass model.dim=32 to change values in LMTransformerArgsgs
    or just name=tictac for top level attributes.

    The behavior here is as follows:
    1. We instantiate TrainArgs with its default values
    2. We override those default values with the ones in the provided config file
    3. We override the result with the additional arguments provided through command line

    For example, if the config is the following

    model:
        dim: 128
        n_layers: 4

    and you call train.py with train.py model.dim=64

    Then the final TrainArgs will have

    model:
        dim: 64
        n_layers: 4

    Plus all the default values in TrainArgs dataclass.
    """
    cli_args = OmegaConf.from_cli()
    file_cfg = OmegaConf.load(cli_args.config)
    # We remove 'config' attribute from config as the underlying DataClass does not have it
    del cli_args.config

    default_cfg = OmegaConf.structured(TrainArgs())
    cfg = OmegaConf.merge(default_cfg, file_cfg, cli_args)
    cfg = OmegaConf.to_object(cfg)

    train(cfg)


if __name__ == "__main__":
    main()
