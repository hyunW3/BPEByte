# LAMBADA in the cloze format of Brown et al. (2020)

Reproduces `tab:lambada_gpt3` and the BLT format-sensitivity claim of Section 5.1.

Task YAMLs: `lingua/eval_tasks/lambada_gpt3/` (found through the default task dir `lingua/eval_tasks`).
`lambada_openai_gpt3` = "<passage without its last word> ____. ->" + " <word>"; `lambada_gpt3_answer` replaces
"->" with "Answer:". Both equal lm-eval's `lambada_openai_cloze_yaml` except `target_delimiter: ""`; the released
task puts two spaces before the answer in the demonstrations (0.0% at 3/5 shots for every model).

| Part | Command |
|---|---|
| (a) standard 0/3/5-shot | `SHOT=k TASKS=lambada_openai SUFFIX=lambada bash scripts/probes/std_bench/run_std_bench.sh <model>` |
| (a) cloze 3/5-shot | `SHOT=k TASKS=lambada_openai_gpt3 SUFFIX=gpt3 bash run_lambada_gpt3.sh <model>` |
| (b) first 1,000 items, 5-shot | `SHOT=5 LIMIT=1000 TASKS=lambada_openai_gpt3` and `TASKS=lambada_gpt3_answer` with `run_lambada_gpt3.sh`; the standard columns are the first 1,000 items of the full runs |
| (b) Same parse | `runpy.sh dump_prompts.py`; `runpy.sh dump_gpt3_prompts.py` (exact scored prompts); `runpy.sh patch_starts.py --model llama|aunet|bpebyte` (CPU), `GPU=0 runext.sh blt patch_starts.py --model blt`, `GPU=0 runext.sh hnet patch_starts.py --model hnet`; `runext.sh blt starts_t1609.py $LAMBADA_TMP/starts_blt.json $LAMBADA_TMP` (BLT at theta = 1.61 from the same entropies); `python same_parse.py $LAMBADA_TMP/starts_*.json` ("strict" row); `python patch_compare.py` (patches per answer) |

`<model>` is a `models.py` registry name (`llama_1.3b`, `aunet_1.3b`, `bpebyte_1.3b`, `blt_1b`, `blt_1b_t1609`,
`hnet_1stage_XL`). Few-shot seed 1234; answer-parse items: 500 random items (`random.seed(0)`).
Intermediate files go to `$LAMBADA_TMP` (default `/tmp/lambada_gpt3`).
