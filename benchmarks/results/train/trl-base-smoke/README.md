# smoke: TRL plumbing for the base families (not a result)

**This is a plumbing check, not a training result.** The model is
`trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`, a random-weight test model, so every
completion is noise and every reward is 0. It shows only that
[`examples/python/trl_grpo.py`](../../../../examples/python/trl_grpo.py) runs end to end
through TRL's `GRPOTrainer` on both paths of `opsgym.integrations.trl`.

```bash
cd train && uv sync --extra cpu && cd ..          # TRL 1.20.0, transformers, torch 2.11.0+cpu (train/uv.lock)
train/.venv/bin/python examples/python/trl_grpo.py --cpu \
    --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 --families knapsack,jobshop \
    --n 4 --max-steps 2 --num-generations 2 --max-completion-length 32 [--tools]
```

| file | path | what TRL logged |
|---|---|---|
| `smoke.reward_func.train_log.jsonl` | `reward_funcs=reward_func` | 2 optimizer steps; the reward column is `rewards/opsgym_reward/mean` |
| `smoke.environment_factory.train_log.jsonl` | `environment_factory=environment_factory()` (`--tools`) | 2 optimizer steps; TRL found the tools (`tools/call_frequency` is logged) and the reward column is `rewards/OpsToolEnv/mean` |

Run on the working tree that was committed with this file (parent `f0a3d99`), on a
shared Intel i9-12950HX (24 threads, 62 GB, CPU only; load average 87–99 at the end of
the run). Step times in the logs reflect that load, not opsgym.
