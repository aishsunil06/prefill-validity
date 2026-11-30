# Does prefilling put a model in the same state as generating?

Cross-model interpretability rests on an assumption that is rarely measured: if
you **prefill** model M with text written by model N and then probe M's
internals, you are told something about how M would behave on its own output.
This repo measures the gap between those two situations on open-weight models
small enough to run on a laptop CPU.

**Result in one line:** prefilled text costs the model **0.296 nats/token** in
likelihood, yet its representational geometry is **indistinguishable** from the
model's own text (mean CKA gap of **+0.0015** across 25 layers). The divergence
appears only at the final layer.

A second result is negative and is the more useful one: the probe-transfer
metric this study was designed around **cannot discriminate**, and a control
condition is what revealed it.

## Setup

| | |
|---|---|
| Analysed model (M) | `Qwen2.5-0.5B-Instruct` |
| Prefill source (N) | `SmolLM2-360M-Instruct` (different family) |
| Prompts | 100 from `tatsu-lab/alpaca`, balanced code vs prose |
| Usable | 87 (13 dropped for continuations under 24 tokens) |
| Continuation | 96 new tokens, temperature 0.8, top-p 0.95 |
| Hardware | 10-core CPU, float32, no GPU |

Four conditions, all teacher-forced through M, pooled over continuation tokens
only:

| Condition | What it is | Role |
|---|---|---|
| `self_a` | M's own continuation, seed 0 | reference |
| `self_b` | M's own continuation, seed 1 | **floor**: cost of merely resampling |
| `other` | N's continuation, re-encoded with M's tokenizer | **the measurement** |
| `shuffled` | `self_a` with its words permuted | **control**: word order destroyed |

`self_b` is the control that makes the result readable. A low self-vs-other
score means nothing on its own, because the two continuations are different
text; `self_b` measures how much divergence comes from that alone.

## 1. Likelihood: prefilling costs ~0.3 nats/token

Mean NLL per continuation token under M (95% CI):

| Condition | NLL | vs `self_a` |
|---|---|---|
| `self_b` | 0.747 +/- 0.078 | -0.041 |
| `self_a` | 0.788 +/- 0.072 | -- |
| `other` | **1.084 +/- 0.108** | **+0.296** |
| `shuffled` | 6.436 +/- 0.143 | +5.648 |

Resampling its own text costs the model nothing. Reading another model's text
costs it 0.296 nats/token, a real but modest penalty: roughly 7x smaller than
the gap to the `self_b` floor would have to be before prefilled text looked
like noise.

## 2. Representation: no detectable difference until the last layer

Linear CKA to `self_a`, with a random-permutation baseline for calibration
(CKA carries a positive small-sample bias, so bare values are not readable
without it):

| Layer | `self_b` | `other` | `shuffled` | random |
|---|---|---|---|---|
| 0 | 0.575 | 0.614 | 0.781 | 0.106 |
| 4 | 0.787 | 0.778 | 0.931 | 0.192 |
| 8 | 0.860 | **0.861** | 0.949 | 0.176 |
| 12 | 0.844 | 0.844 | 0.945 | 0.195 |
| 16 | 0.867 | 0.865 | 0.957 | 0.205 |
| 20 | 0.857 | 0.879 | 0.954 | 0.251 |
| 24 | 0.851 | **0.794** | 0.801 | 0.211 |

Through the stack, prefilled text is as similar to the model's own text as a
second sample of that text is: the mean gap over all 25 layers is **+0.0015**.
At the **final layer** prefilled drops to 0.794 against 0.851, which is where
the likelihood penalty in section 1 lives.

For the question this repo asks, that is a qualified yes: mid-stack
interpretability on prefilled text is probably reading the same geometry, while
anything read off the final layer or the output distribution is not.

## 3. The probe-transfer test does not work, and the control proved it

The intended headline was: train a linear probe on activations from
self-generated text, apply it to prefilled text, report the AUC lost. It
transferred nearly perfectly.

| Train on `self_a`, test on | AUC (layer 3) | 95% CI |
|---|---|---|
| held-out `self_a` (5-fold CV) | 0.966 | -- |
| `self_b` (control) | 0.988 | [0.962, 1.000] |
| `other` (prefilled) | 0.963 | [0.916, 0.996] |
| `shuffled` | **0.999** | -- |

Prefill cost is +0.025 AUC with overlapping intervals, which in isolation reads
as "prefilling is free."

That reading is wrong. **`shuffled` scored 0.999.** A probe that is perfect on
word-shuffled text is separating classes on bag-of-words topic, not on anything
about how the text was produced. The code-vs-prose label was recoverable from
lexical content alone, so this test cannot distinguish between any of the
conditions and its transfer number carries no information about prefilling.

The conclusion is about the method, not the models: **probe transfer only
measures what this study wanted if the probe's label is not lexically
recoverable.** The shuffle control is cheap and should be standard whenever a
probe-transfer result is reported.

## Limitations

- One model pair at 0.4-0.5B. Nothing here establishes that the result holds at
  7B+, nor for a true teacher/student distilled pair, which is the case the
  motivating application actually cares about.
- `n = 87`. The CKA bias correction matters at this size and the AUC intervals
  are wide.
- `shuffled` turns out to be a word-order control, not a content control: it
  keeps the identical token multiset, which is why its CKA is the highest of
  any condition and its layer-0 cosine (0.953) exceeds even `self_b` (0.864).
  A content control would need different text on the same topic.
- Mean-pooling over continuation tokens discards position. A per-position
  analysis could show divergence concentrated early in the continuation, where
  prefilling should matter most.

## Reproducing

```bash
python src/test_metrics.py      # metric sanity checks, incl. the CKA bias
python src/build_prompts.py     # -> out/prompts.json
python src/run_experiment.py    # phase 1 then phase 2, checkpoints every 10
python src/analyze.py           # -> out/results.json
```

Two models never coexist in memory (phase 1 frees N before M loads) and
activations are pooled before they reach disk; raw hidden states for this
design would be about 44 GB.

## Next

The informative version of test 3 needs a label that survives a shuffle
control: a property of *how* text was produced rather than what it is about.
The natural candidate is a genuine teacher/student distilled pair, where the
question becomes whether a probe trained on the student's own generations
predicts behaviour the teacher exhibits.
