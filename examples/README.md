# Examples

Seven runnable scripts, no arguments, no network, no weights. Each one answers a
single question and prints the numbers it used.

| script | question it answers |
|---|---|
| `01_plan_a_budget.py` | what fits in 3 GiB, and what is actually a choice |
| `02_roofline.py` | why this model does 52 tok/s here and 27 tok/s there |
| `03_speculative.py` | when draft/verify wins, and proof it does not change the output |
| `04_prefetch.py` | why the routing-aware predictor beats frequency counting |
| `05_agent_loop.py` | what a tool loop does when the sandbox says no |
| `06_server_client.py` | the HTTP surface, using only the standard library |
| `07_training_compare.py` | GRPO vs per-token advantage, including the ablation |

```bash
python examples/02_roofline.py
```
