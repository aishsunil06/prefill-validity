"""Does a model's internal state on PREFILLED text behave like its state on
text it generated itself?

Model M is the one we analyse. Model N (different family) stands in for the
"teacher" whose generations get prefilled into M.

Four conditions, all teacher-forced through M:
  self_a    M's own sampled continuation (seed 0)
  self_b    M's own sampled continuation (seed 1)  -> within-distribution FLOOR
  other     N's continuation, re-encoded with M's tokenizer -> THE MEASUREMENT
  shuffled  self_a with its words permuted -> degenerate CEILING

Everything is compared against self_a. self_b bounds how much divergence is
just "a different sample of my own text"; shuffled bounds the far end.

MEMORY: the two models are loaded in SEPARATE PHASES and never coexist, because
holding both in float32 (~3.4 GB) alongside a browser and Docker was enough to
get this run OOM-killed on a 16 GB machine. Phase 1 writes N's generations to
disk and frees N; phase 2 loads M only.

CHECKPOINTS: phase 2 saves every CKPT_EVERY prompts and resumes from whatever
is already on disk, so an interrupted run loses at most CKPT_EVERY prompts.
"""
import gc, json, sys, time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
M_ID = "Qwen/Qwen2.5-0.5B-Instruct"
N_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
MAX_NEW = 96
MIN_TOK = 24
CKPT_EVERY = 10
CONDS = ["self_a", "self_b", "other", "shuffled"]
torch.set_num_threads(10)


def load(mid):
    tok = AutoTokenizer.from_pretrained(mid)
    mod = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32)
    mod.eval()
    return tok, mod


def chat(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(tok, mod, prompt, seed):
    torch.manual_seed(seed)
    ids = tok(chat(tok, prompt), return_tensors="pt")
    out = mod.generate(**ids, max_new_tokens=MAX_NEW, do_sample=True,
                       temperature=0.8, top_p=0.95,
                       pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)


@torch.no_grad()
def analyse(tokM, modM, prompt, cont_text, n_keep):
    """Teacher-force prompt+continuation through M.

    Returns per-layer mean-pooled hidden states over the continuation span
    only, plus mean NLL per continuation token. Pooling happens here so raw
    activations never touch disk (they would be ~44 GB).
    """
    p_ids = tokM(chat(tokM, prompt), return_tensors="pt")["input_ids"]
    c_ids = tokM(cont_text, return_tensors="pt", add_special_tokens=False)["input_ids"][:, :n_keep]
    ids = torch.cat([p_ids, c_ids], dim=1)
    out = modM(ids, output_hidden_states=True)

    s, e = p_ids.shape[1], ids.shape[1]
    pooled = np.stack([h[0, s:e].mean(0).numpy() for h in out.hidden_states])
    logits = out.logits[0, s - 1:e - 1]
    nll = torch.nn.functional.cross_entropy(logits, ids[0, s:e], reduction="mean").item()
    del out
    return pooled.astype(np.float32), nll


def phase1_other(rows):
    """Generate N's continuations, then free N before M is ever loaded."""
    f = OUT / "gen_other.json"
    done = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    todo = [i for i in range(len(rows)) if str(i) not in done]
    if not todo:
        print(f"phase1: all {len(done)} already generated", flush=True)
        return done

    tokN, modN = load(N_ID)
    print(f"phase1: loaded N {N_ID}, {len(todo)} to go", flush=True)
    t0 = time.time()
    for k, i in enumerate(todo):
        done[str(i)] = generate(tokN, modN, rows[i]["prompt"], 0)
        if (k + 1) % CKPT_EVERY == 0 or k + 1 == len(todo):
            f.write_text(json.dumps(done), encoding="utf-8")
            print(f"  phase1 {len(done)}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
    del modN, tokN
    gc.collect()
    print("phase1: N freed", flush=True)
    return done


def phase2(rows, other_texts):
    ck = OUT / "ckpt.npz"
    store = {c: [] for c in CONDS}
    nlls = {c: [] for c in CONDS}
    labels, kept = [], []
    if ck.exists():
        z = np.load(ck)
        for c in CONDS:
            store[c] = list(z[f"act_{c}"])
            nlls[c] = list(z[f"nll_{c}"])
        labels, kept = list(z["labels"]), list(z["kept"])
        print(f"phase2: resuming, {len(kept)} already done", flush=True)

    # Interleave the two classes. prompts.json lists all of class 1 then all of
    # class 0, so processing in file order leaves any partial/interrupted run
    # single-class and the probe cannot be fit at all. Interleaving keeps every
    # checkpoint analysable.
    remaining = [i for i in range(len(rows)) if i not in set(kept)]
    by_cls = {}
    for i in remaining:
        by_cls.setdefault(rows[i]["label"], []).append(i)
    have = {}
    for i in kept:
        have[rows[i]["label"]] = have.get(rows[i]["label"], 0) + 1
    # drain the under-represented class first, then alternate
    todo = []
    order = sorted(by_cls, key=lambda c: have.get(c, 0))
    deficit = have.get(order[-1], 0) - have.get(order[0], 0) if len(order) > 1 else 0
    for _ in range(deficit):
        if by_cls[order[0]]:
            todo.append(by_cls[order[0]].pop(0))
    while any(by_cls.values()):
        for c in order:
            if by_cls[c]:
                todo.append(by_cls[c].pop(0))
    if not todo:
        print("phase2: nothing to do", flush=True)
    else:
        tokM, modM = load(M_ID)
        print(f"phase2: loaded M {M_ID}, {len(todo)} to go", flush=True)
        rng = np.random.default_rng(0)
        t0, skipped = time.time(), 0
        for k, i in enumerate(todo):
            p = rows[i]["prompt"]
            texts = {"self_a": generate(tokM, modM, p, 0),
                     "self_b": generate(tokM, modM, p, 1),
                     "other": other_texts[str(i)]}
            w = texts["self_a"].split()
            rng.shuffle(w)
            texts["shuffled"] = " ".join(w)

            lens = {c: len(tokM(t, add_special_tokens=False)["input_ids"]) for c, t in texts.items()}
            n_keep = min(lens.values())
            if n_keep < MIN_TOK:
                skipped += 1
                continue
            for c in CONDS:
                pooled, nll = analyse(tokM, modM, p, texts[c], n_keep)
                store[c].append(pooled)
                nlls[c].append(nll)
            labels.append(rows[i]["label"])
            kept.append(i)

            if (k + 1) % CKPT_EVERY == 0 or k + 1 == len(todo):
                np.savez_compressed(ck, labels=np.array(labels), kept=np.array(kept),
                                    **{f"act_{c}": np.stack(store[c]) for c in CONDS},
                                    **{f"nll_{c}": np.array(nlls[c]) for c in CONDS})
                print(f"  phase2 {len(kept)} kept, {skipped} skipped, "
                      f"{time.time()-t0:.0f}s", flush=True)

    np.savez_compressed(OUT / "activations.npz",
                        labels=np.array(labels), kept=np.array(kept),
                        **{f"act_{c}": np.stack(store[c]) for c in CONDS},
                        **{f"nll_{c}": np.array(nlls[c]) for c in CONDS})
    print(f"saved {OUT/'activations.npz'} n={len(labels)} "
          f"shape={np.stack(store['self_a']).shape}", flush=True)


def main():
    rows = json.loads((OUT / "prompts.json").read_text(encoding="utf-8"))
    print(f"{len(rows)} prompts", flush=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    other = phase1_other(rows)
    if which != "phase1":
        phase2(rows, other)


if __name__ == "__main__":
    main()
