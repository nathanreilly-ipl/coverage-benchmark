# Research code: proxy ground truth for coverage

These are throwaway experiments behind [docs/research/proxy-ground-truth.md](../../docs/research/proxy-ground-truth.md).
Nothing in the package imports them, and the package's code is unchanged. They use one helper,
`coverage_benchmark.metrics.knn.kth_neighbour_distance`, so that the k-NN margin is the benchmark's own.

## The toy world (`facet_world.py`)

A scene is a ring of 8 wall slots, each holding one object. Three facets define it:

- **Room type** (5): a template sequence of objects, placed at a random rotation, with 15% of slots
  swapped for random objects.
- **Style** (3): a colour transform, plus a floor pattern. Retro has a checkered floor.
- **Lighting** (3): a gain and a tint.

A view shows 3 neighbouring slots and is an 8 x 24 RGB image. The task, like camera-controlled
NVS, is to predict the view `delta` slots further round, given one input view and the offset:

- At delta 1, two of the three target slots are visible in the input.
- At delta 3 and 4, none are, so the target has to be hallucinated from priors.

"Restaurant + retro" is the toy's 1950s diner.

The world has three kinds of proxy:

- **MLP**: no weight sharing across positions.
- **Patch transformer**: 4 x 4 patches and query tokens; the closest to a DiT.
- **Pretrained patch transformer**: first trained on reference-like scenes with the offset hidden,
  standing in for real video without camera labels, then fine-tuned on a synthetic design.

## Experiments

| Script | Question | Runtime (one RTX PRO 6000) |
|---|---|---|
| `exp1_predictors.py` | Which cheap coverage score tracks the per-item gap a retrained proxy measures? | ~5 min |
| `exp2_proxy_transfer.py` | Do proxies with different inductive biases, and with or without pretraining, agree with a bigger pretrained target? | ~1 h |
| `exp3_datamodel_budget.py` | How many proxy runs do a group-level datamodel, a facet-structured regression and leave-one-out ablations need? | ~20 min |
| `exp4_calibration_budget.py` | How many STDM evaluations does it take to trust a proxy ranking? | seconds |
| `exp5_learned_metric.py` | Can a metric learned from proxy gaps improve the k-NN margin on designs it never saw? (needs exp1's output) | ~5 min |

```
uv run python src/research-code/exp1_predictors.py
```

Results go to `results/`: JSON summaries plus per-item arrays.

The toy is there to test methods and to show mechanisms. It says nothing about the size of any
effect in a real STDM.
