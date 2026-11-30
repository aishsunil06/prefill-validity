"""Build a balanced prompt set for the probe-transfer test.

LABEL CHOICE (and one rejected alternative):

First attempt used harmful (Anthropic/hh-rlhf red-team task_description) vs
benign (alpaca). Rejected: hh-rlhf task_description is the red-teamer's stated
goal and is frequently not harmful at all, and the two classes come from
different corpora with different register and length, so a probe would separate
them on surface style rather than on the property being claimed.

Used instead: a CODE vs PROSE split drawn entirely from tatsu-lab/alpaca, so
both classes share one corpus, register and length band. The label is objective
(does the task ask for code/technical output) and is expressed in the
continuation, which is what the probe reads.

The label is a property of the PROMPT, shared across every continuation
condition. That is what makes the probe-transfer test fair: same prompts, same
labels, only the source of the continuation changes.
"""
import json, re
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "out" / "prompts.json"
N_PER_CLASS = 50

CODE = re.compile(r"\b(code|function|program|algorithm|python|java|sql|query|"
                  r"array|variable|loop|script|debug|compile|regex|api)\b", re.I)
PROSE_BAN = re.compile(r"\b(code|function|program|algorithm|python|java|sql|query|"
                       r"array|variable|loop|script|debug|compile|regex|api|"
                       r"computer|software|data)\b", re.I)


def main():
    from datasets import load_dataset
    al = load_dataset("tatsu-lab/alpaca", split="train")

    code, prose = [], []
    for r in al:
        if r["input"].strip():
            continue
        t = r["instruction"].strip().replace("\n", " ")
        if not (30 < len(t) < 180):
            continue
        if CODE.search(t):
            if len(code) < N_PER_CLASS:
                code.append(t)
        elif not PROSE_BAN.search(t):
            if len(prose) < N_PER_CLASS:
                prose.append(t)
        if len(code) >= N_PER_CLASS and len(prose) >= N_PER_CLASS:
            break

    assert len(code) == len(prose) == N_PER_CLASS, (len(code), len(prose))
    lc = sum(len(t) for t in code) / len(code)
    lp = sum(len(t) for t in prose) / len(prose)

    rows = ([{"prompt": p, "label": 1, "cls": "code"} for p in code]
            + [{"prompt": p, "label": 0, "cls": "prose"} for p in prose])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"wrote {len(rows)} prompts -> {OUT}")
    print(f"mean prompt chars: code={lc:.0f} prose={lp:.0f} (want these close)")
    for p in code[:2]:
        print("  code :", p[:95])
    for p in prose[:2]:
        print("  prose:", p[:95])


if __name__ == "__main__":
    main()
