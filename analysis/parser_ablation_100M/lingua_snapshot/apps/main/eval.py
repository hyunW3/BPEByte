# Copyright (c) Meta Platforms, Inc. and affiliates.

# Cap CPU thread pools BEFORE torch / tiktoken(rayon) / lm-eval import (uncapped -> ~68 spinning
# threads/proc on a 72-core box -> oversubscription, ~0% GPU). setdefault: launch-script env wins.
import os as _os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import logging
import os
from pathlib import Path
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from typing import Any, List, Optional, Tuple, Union
from lm_eval import simple_evaluate
from lm_eval.tasks import TaskManager
from lm_eval.utils import handle_non_serializable
# Realistic-typo noisy-QUESTION HellaSwag suite (sentinel "hellaswag_typo"). Lives in apps.aunet
# but is model-agnostic (multiple_choice loglikelihood), so the Llama/BPE baseline can run it too.
from apps.aunet.eval_typo import expand_typo_tasks, summarize_typo
from apps.aunet.eval_typo_ds import expand_typo_ds_tasks, summarize_typo_ds
from apps.aunet.eval_noise import expand_noise_tasks, summarize_noise  # BLT Table 3 noised-HellaSwag
from apps.aunet.eval_cute import expand_cute_tasks, summarize_cute  # CUTE char-manipulation suite
from apps.aunet.eval_g2p import expand_g2p_tasks  # CMUdict G2P proxy (BLT Table 3 phonology row)
from apps.aunet.eval_pbp import pop_pbp_sentinel, run_pbp, load_items  # PBP (cut-point BPC)
from apps.aunet.eval_pbp_mc import pop_pbp_mc_sentinel, run_pbp_mc  # PBP — MCQ boundary (Exp B)
from apps.aunet.eval_despace_mc import pop_despace_mc_sentinel, run_despace_mc  # despace — MCQ prompt space-strip
from apps.aunet.eval_brittle_mc import pop_brittle_mc_sentinel, run_brittle_mc  # BrittleBench-style prompt perturbations
from omegaconf import OmegaConf
import torch
from apps.main.generate import (
    PackedCausalTransformerGenerator,
    PackedCausalTransformerGeneratorArgs,
    load_consolidated_model_and_tokenizer,
)
from apps.main.transformer import LMTransformer, LMTransformerArgs
from lingua.args import dump_config
from lingua.checkpoint import CONSOLIDATE_FOLDER, consolidate_checkpoints
from lingua.data import init_choice_state, setup_sources
from lingua.distributed import (
    DistributedArgs,
    dist_mean_dict,
    get_global_rank,
    get_world_size,
    setup_torch_distributed,
)

EVAL_FOLDER_NAME = "{:010d}"

logger = logging.getLogger()


@dataclass
class LMHarnessArgs:
    tasks: Optional[List[Any]] = None
    num_fewshot: Optional[int] = None
    device: Optional[str] = None
    use_cache: Optional[str] = None
    cache_requests: bool = False
    rewrite_requests_cache: bool = False
    delete_requests_cache: bool = False
    limit: Optional[Union[int, float]] = None
    bootstrap_iters: int = 100000
    check_integrity: bool = False
    write_out: bool = False
    log_samples: bool = True
    system_instruction: Optional[str] = None
    apply_chat_template: Union[bool, str] = False
    fewshot_as_multiturn: bool = False
    gen_kwargs: Optional[str] = None
    verbosity: str = "INFO"
    predict_only: bool = False
    random_seed: int = 0
    numpy_random_seed: int = 1234
    torch_random_seed: int = 1234
    fewshot_random_seed: int = 1234
    # Allow lm-eval to execute model-generated code for code benchmarks (mbpp/humaneval).
    # Required by simple_evaluate for those tasks; also needs HF_ALLOW_CODE_EVAL=1 in the env.
    confirm_run_unsafe_code: bool = False
    # Directory of custom lm-eval task YAMLs to register (e.g. FLORES-200) via TaskManager.
    include_path: Optional[str] = None

@dataclass
class ValidationArgs:
    max_steps: Optional[int] = None # If None the whole validation file is used -> /!\ This number of steps is gpu dependent (100 max steps on 8 gpus = 800 steps on 1 gpu)
    use_val_from_train_src: bool = True # Use the validation set from training sources
    root_dir: str = ""
    sources: List[str] = field(default_factory=list) # Other sources to eval on

@dataclass
class EvalArgs:
    name: str = "evals"
    dump_dir: Optional[str] = None
    metric_log_dir: Optional[str] = None
    ckpt_dir: str = ""
    generator: PackedCausalTransformerGeneratorArgs = field(
        default_factory=PackedCausalTransformerGeneratorArgs
    )
    harness: Optional[LMHarnessArgs] = field(default_factory=LMHarnessArgs)
    validation: Optional[ValidationArgs] = field(default_factory=ValidationArgs)

    wandb: Optional[Any] = None

    global_step: Optional[int] = None  # for in-training evaluation

    # PBP eval (sentinel "pbp"): path to a JSONL of {stratum, prefix, boundary, word} items from
    # apps.aunet.data.pbp_gen. None -> the curated eval_pbp.PBP_ITEMS set.
    pbp_items_path: Optional[str] = None


def all_dicts_same(dict_list):
    if not dict_list:  # Check if the list is empty
        return True

    # Compare each dictionary to the first one
    first_dict = dict_list[0]
    return all(d == first_dict for d in dict_list)


class MockAccelerator:
    def gather(self, tensor):
        l = [torch.zeros_like(tensor) for _ in range(get_world_size())]
        torch.distributed.all_gather(l, tensor)
        return torch.stack(l)

    def wait_for_everyone(self):
        torch.distributed.barrier()


# Light wrapper around generator for lm-eval harness
class EvalHarnessLM(LM):
    def __init__(self, generator):
        super().__init__()
        self.generator = generator
        self.accelerator = MockAccelerator()
        self._rank = get_global_rank()
        self._world_size = get_world_size()
        self._device = generator.device

    def all_gather(self, tensor):
        # lm-eval's distributed request padding calls lm.all_gather and expects a
        # [world_size]-shaped tensor. The LM base class default is a no-op, which
        # collapses a 0-dim count tensor to a scalar (breaking max()/indexing).
        return self.accelerator.gather(tensor)

    def gather_object(self, obj, dst=0):
        # lm-eval's evaluate() gathers each rank's per-doc metrics/samples with
        # lm.gather_object() before scoring. The LM base default returns [obj] (LOCAL
        # ONLY), so under N-way data parallelism only rank 0's 1/N shard gets scored
        # (e.g. limit=50 over 4 ranks -> metrics over ~13 docs). Gather from every rank
        # so the full `limit` is scored. Returns a length-world_size list on all ranks.
        ws = get_world_size()
        if ws == 1:
            return [obj]
        out = [None for _ in range(ws)]
        torch.distributed.all_gather_object(out, obj)
        return out

    def generate_until(self, requests: List[Instance]) -> List[str]:
        # lm-eval batches generate_until requests from MANY tasks together, each with its own
        # gen args (until, max_gen_toks, sampling). Group by gen args, generate each group with
        # its own settings, then reassemble in the original request order.
        results: List[Optional[str]] = [None] * len(requests)
        groups = defaultdict(list)  # gen-arg key -> [(orig_idx, prompt)]
        gen_args_by_key = {}
        for i, req in enumerate(requests):
            prompt, ga = req.args
            key = json.dumps(
                {k: ga.get(k) for k in ("until", "temperature", "top_p", "top_k", "max_gen_toks", "do_sample")},
                sort_keys=True, default=str,
            )
            groups[key].append((i, prompt))
            gen_args_by_key[key] = ga
        for key, items in groups.items():
            ga = gen_args_by_key[key]
            until = ga.get("until", [])
            # Honor lm-eval's per-task generation length so answers are not truncated.
            # Token-level model: 1 generated token == 1 lm-eval token.
            max_gen_toks = ga.get("max_gen_toks", 256)
            self.generator.max_gen_len = max_gen_toks
            self.generator.temperature = ga.get("temperature", 0.0)
            self.generator.top_p = ga.get("top_p", None)
            self.generator.top_k = ga.get("top_k", None)
            self.generator.until = until
            # max_until_size is set once in __init__ (until empty -> 1) and not recomputed when
            # until changes; without this, multi-token stops never match and generation rambles
            # to max_gen_len. Recompute for the current stop set.
            self.generator.max_until_size = max((len(e) for e in until), default=1)
            prompts = [p for _, p in items]
            gens, _, _ = self.generator.generate(prompts)
            # Truncation guard: with stop sequences, a generation containing none of them
            # almost certainly hit max_gen_len (answer truncated).
            if until:
                n_trunc = sum(1 for g in gens if not any(e in g for e in until))
                if n_trunc:
                    logger.warning(
                        f"generate_until: {n_trunc}/{len(gens)} generations reached max_gen_len "
                        f"without a stop sequence (possible answer truncation; max_gen_toks={max_gen_toks})"
                    )
            for (idx, _), g in zip(items, gens):
                for e in until:
                    g = g.replace(e, "")
                results[idx] = g
        return results

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        prompts, continuations = zip(*[req.args for req in requests])
        inputs = [req.args[0] + req.args[1] for req in requests]
        max_gen_len = self.generator.max_gen_len
        # We temporarily lower max gen len
        self.generator.max_gen_len = 1
        _, lls, greedy = self.generator.generate(inputs)
        results = []
        for p, ll, gr in zip(prompts, lls, greedy):
            p_len = len(self.generator.tokenizer.encode(p, add_bos=False, add_eos=False))
            results.append((ll[p_len:].sum().item(), gr[p_len:].all().item()))

        self.generator.max_gen_len = max_gen_len
        return results

    def loglikelihood_rolling(self, requests: List[Instance]) -> List[float]:
        prompts = [req.args[0] for req in requests]
        max_gen_len = self.generator.max_gen_len
        # We temporarily lower max gen len
        self.generator.max_gen_len = 1
        _, lls, _ = self.generator.generate(prompts)
        results = []
        for ll in lls:
            results.append((ll.sum().item(),))
        self.generator.max_gen_len = max_gen_len

        return results
    

def eval_on_val(generator, val_args: ValidationArgs, train_cfg):
    srcs = {}
    for src in val_args.sources:
        path = os.path.join(val_args.root_dir, src)
        srcs[path] = 1.0
    if val_args.use_val_from_train_src:  # only add train sources when requested (they need *.val.jsonl)
        for src in train_cfg.data.sources:
            path = os.path.join(train_cfg.data.root_dir, src)
            srcs[path] = 1.0

    multi_state = init_choice_state("", srcs, 0, get_global_rank(), get_world_size(), "*.val.jsonl")
    path_to_iter = setup_sources(multi_state)

    max_gen_len = generator.max_gen_len
    # We temporarily lower max gen len
    generator.max_gen_len = 1

    all_val_metrics = {}
    for src in path_to_iter:
        jsonl_iterator = path_to_iter[src]
        texts = []
        logger.info(f"Running validation on {src}...")
        for step, (content, state) in enumerate(jsonl_iterator):
            if state['current_iter'] > 0 or (val_args.max_steps is not None and step >= val_args.max_steps):
                break
            content_key = "text" if ("text" in content) else "content"
            texts.append(content[content_key])
        
        _, loglikelihood, _ = generator.generate(texts)

        metrics = defaultdict(list)
        for i, ll in enumerate(loglikelihood):
            tmp = ll.sum().item()
            metrics['nll'].append(tmp)
            metrics['nll_per_token'].append(tmp / len(ll))
            metrics['nll_per_char'].append(tmp / len(texts[i]))
            metrics['nll_per_byte'].append(tmp / len(texts[i].encode('utf-8')))

            metrics['avg_seqlen'].append(len(ll))
        
        for m in metrics:
            metrics[m] = sum(metrics[m]) / len(metrics[m])
        metrics.update(dist_mean_dict(metrics))
        logger.info(f"Validation on {src} done. Metrics: {metrics}")

        name = os.path.basename(src)
        if name in all_val_metrics:
            logger.warning(f"Duplicate source name {name}, path {src} in validation sources, renaming to {name}_1")
            name = f"{name}_1"
        all_val_metrics[name] = metrics

    generator.max_gen_len = max_gen_len

    return all_val_metrics

def launch_eval(cfg: EvalArgs):
    if not torch.distributed.is_initialized():
        setup_torch_distributed(DistributedArgs())
    if (
        Path(cfg.ckpt_dir).exists()
        and (Path(cfg.ckpt_dir) / "params.json").exists()
        and next(Path(cfg.ckpt_dir).glob("*.pth"), None) is not None
    ):
        consolidate_path = Path(cfg.ckpt_dir)
    else:
        consolidate_path = Path(cfg.ckpt_dir) / CONSOLIDATE_FOLDER
        if not consolidate_path.exists() and get_global_rank() == 0:
            consolidate_path = consolidate_checkpoints(cfg.ckpt_dir)

    Path(cfg.dump_dir).mkdir(parents=True, exist_ok=True)
    dump_config(cfg, Path(cfg.dump_dir) / "config.yaml", log_config=False)

    consolidate_path = str(consolidate_path)
    torch.distributed.barrier()
    logger.info("Loading model")
    model, tokenizer, train_cfg = load_consolidated_model_and_tokenizer(
        consolidate_path,
        model_cls=LMTransformer,
        model_args_cls=LMTransformerArgs,
    )
    logger.info("Model loaded")
    model.eval()
    generator = PackedCausalTransformerGenerator(cfg.generator, model, tokenizer)

    wrap = EvalHarnessLM(generator)
    harness_kwargs = asdict(cfg.harness)
    # BLT Table 3 noised-HellaSwag (sentinel "hellaswag_noise" -> 15 variants). No-op otherwise.
    harness_kwargs["tasks"] = expand_noise_tasks(
        harness_kwargs.get("tasks"), base_seed=cfg.harness.numpy_random_seed
    )
    # Expand the realistic-typo noisy-QUESTION HellaSwag suite (sentinel "hellaswag_typo")
    # into its 8 ConfigurableTask variants (+ clones stock hellaswag). No-op otherwise.
    harness_kwargs["tasks"] = expand_typo_tasks(
        harness_kwargs.get("tasks"), base_seed=cfg.harness.numpy_random_seed
    )
    # Other-downstream typo sentinels (boolq_typo/piqa_typo/arc_easy_typo/arc_challenge_typo).
    harness_kwargs["tasks"] = expand_typo_ds_tasks(
        harness_kwargs.get("tasks"), base_seed=cfg.harness.numpy_random_seed
    )
    # CMUdict G2P proxy sentinel ("phonology_g2p").
    harness_kwargs["tasks"] = expand_g2p_tasks(harness_kwargs.get("tasks"))
    # CUTE suite (sentinel "cute" -> 14 cute_<split> YAML tasks resolved via include_path;
    # aggregate rows added post-hoc by summarize_cute). No-op otherwise.
    harness_kwargs["tasks"] = expand_cute_tasks(harness_kwargs.get("tasks"))
    # Register custom task YAMLs (e.g. FLORES-200) via a TaskManager(include_path=...).
    include_path = harness_kwargs.pop("include_path", None)
    # Prompt Boundary Problem (cut-point BPC): pop the "pbp" sentinel; scored directly through
    # wrap.loglikelihood (not an lm-eval task). For Llama this is where PBP shows: the loglikelihood
    # slice at len(encode(prompt)) misaligns when the prompt ends mid-token.
    harness_kwargs["tasks"], run_pbp_flag = pop_pbp_sentinel(harness_kwargs.get("tasks"))
    harness_kwargs["tasks"], run_pbp_mc_flag = pop_pbp_mc_sentinel(harness_kwargs.get("tasks"))
    harness_kwargs["tasks"], run_despace_mc_flag = pop_despace_mc_sentinel(harness_kwargs.get("tasks"))
    harness_kwargs["tasks"], run_brittle_mc_flag = pop_brittle_mc_sentinel(harness_kwargs.get("tasks"))
    task_manager = TaskManager(include_path=include_path) if include_path else None
    if harness_kwargs["tasks"]:
        results = simple_evaluate(wrap, task_manager=task_manager, **harness_kwargs)
    else:
        results = {"results": {}}  # pbp-only run: no lm-eval tasks to evaluate
    # harness.limit takes PRIORITY over the pre-cached PBP corpus (see apps/aunet/eval.py).
    _pbp_limit = cfg.harness.limit if cfg.harness is not None else None
    pbp_results = run_pbp(wrap.loglikelihood, load_items(cfg.pbp_items_path), limit=_pbp_limit) if run_pbp_flag else None
    pbp_mc_results = run_pbp_mc(wrap.loglikelihood, limit=_pbp_limit) if run_pbp_mc_flag else None
    despace_mc_results = run_despace_mc(wrap.loglikelihood, limit=_pbp_limit) if run_despace_mc_flag else None
    brittle_mc_results = run_brittle_mc(wrap.loglikelihood, limit=_pbp_limit) if run_brittle_mc_flag else None
    # Inject the typo-suite aggregate rows (hellaswag_typo_avg + per-op means).
    if get_global_rank() == 0 and isinstance(results, dict) and "results" in results:
        results["results"].update(summarize_typo(results["results"]))
        results["results"].update(summarize_typo_ds(results["results"]))
        results["results"].update(summarize_noise(results["results"]))
        results["results"].update(summarize_cute(results["results"]))  # cute_avg + 3 category means
        if pbp_results:
            results["results"].update(pbp_results)
        if pbp_mc_results:
            results["results"].update(pbp_mc_results)
        if despace_mc_results:
            results["results"].update(despace_mc_results)
        if brittle_mc_results:
            results["results"].update(brittle_mc_results)
    val_results =  None
    if cfg.validation:
        val_results = eval_on_val(generator, cfg.validation, train_cfg)
    if get_global_rank() == 0:
        with open(Path(cfg.dump_dir) / "results.json", "w") as f:
            f.write(json.dumps(results, default=handle_non_serializable))
        logger.info(f"All evaluation results: {results['results']}")
        if val_results is not None:
            with open(Path(cfg.dump_dir) / "validation.json", "w") as f:
                f.write(json.dumps(val_results, default=handle_non_serializable))
            logger.info(f"All validation results: {val_results}")
    if cfg.metric_log_dir and get_global_rank() == 0:
        metric_log_path = Path(cfg.metric_log_dir) / "metrics.eval.jsonl"

        logger.info(f"Writing metric logs to {metric_log_path}")
        timestamp = {
            "created_at": datetime.utcnow().isoformat(),
        }
        if cfg.global_step is not None:
            timestamp["global_step"] = cfg.global_step
        print(
            json.dumps(timestamp | results["results"]),
            file=open(metric_log_path, mode="a"),
            flush=True,
        )

        val_log_path = Path(cfg.metric_log_dir) / "metrics.validation.jsonl"
        if val_results is not None:
            print(
                json.dumps(timestamp | val_results),
                file=open(val_log_path, mode="a"),
                flush=True,
            )
    
    del generator


def main():
    """
    The command line interface here uses OmegaConf https://omegaconf.readthedocs.io/en/2.3_branch/usage.html#from-command-line-arguments
    This accepts arguments as a dot list
    So if the dataclass looks like

    @dataclass
    class DummyArgs:
        name: str
        model: LMTransformerArgsgs

    @dataclass
    class LMTransformerArgsgs:
        dim: int

    Then you can pass model.dim=32 to change values in LMTransformerArgsgs
    or just name=tictac for top level attributes.

    The behavior here is as follows:
    1. We instantiate EvalArgs with its default values
    2. We override those default values with the ones in the provided config file
    3. We override the result with the additional arguments provided through command line

    For example, if the config is the following

    model:
        dim: 128
        n_layers: 4

    and you call eval.py with eval.py model.dim=64

    Then the final TrainArgs will have

    model:
        dim: 64
        n_layers: 4

    Plus all the default values in EvalArgs dataclass.
    """
    cli_args = OmegaConf.from_cli()
    file_cfg = OmegaConf.load(cli_args.config)
    # We remove 'config' attribute from config as the underlying DataClass does not have it
    del cli_args.config

    default_cfg = OmegaConf.structured(EvalArgs())
    cfg = OmegaConf.merge(default_cfg, file_cfg, cli_args)
    cfg = OmegaConf.to_object(cfg)
    launch_eval(cfg)


if __name__ == "__main__":
    main()
