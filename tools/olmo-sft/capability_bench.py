#!/usr/bin/env python3
"""Measure knowledge and reasoning, as opposed to format, across checkpoints.

The post claims instruction tuning changes how a model responds rather than
what it knows. Everything else in `base_probes.py` measures form; this
measures content, so that the claim rests on a number instead of an argument.

Two benchmarks:

  MMLU   5-shot, scored by comparing the logits of " A"/" B"/" C"/" D" at the
         answer position. No generation, so a model cannot fail for emitting
         the right answer in the wrong shape.
  GSM8K  8-shot, generated, scored by extracting the final number.

Both use the *same raw prompt for every checkpoint*, with no chat template
even for the post-trained ones. That is deliberate: format compliance is
measured separately, and holding the prompt fixed is the only way to read a
difference here as a difference in capability. It also means these numbers are
not comparable to the ones on the OLMo model cards, which are produced in chat
format with a different harness.

    python capability_bench.py --model allenai/OLMo-2-0425-1B
    python capability_bench.py --model allenai/OLMo-2-0425-1B-SFT
    python capability_bench.py --model allenai/OLMo-2-0425-1B --adapter out/lora
"""

import argparse
import json
import re

import torch

LETTERS = ["A", "B", "C", "D"]


def mmlu_prompt(dev_rows, row):
    """Standard MMLU 5-shot cloze prompt for one question."""
    subject = row["subject"].replace("_", " ")
    out = [f"The following are multiple choice questions (with answers) about {subject}."]
    for ex in dev_rows:
        body = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, ex["choices"]))
        out.append(f"\n{ex['question']}\n{body}\nAnswer: {LETTERS[ex['answer']]}")
    body = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, row["choices"]))
    out.append(f"\n{row['question']}\n{body}\nAnswer:")
    return "\n".join(out)


def gsm8k_prompt(shots, question):
    out = []
    for ex in shots:
        out.append(f"Question: {ex['question']}\nAnswer: {ex['answer']}")
    out.append(f"Question: {question}\nAnswer:")
    return "\n\n".join(out)


def gold_number(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


NUM = re.compile(r"-?\$?\d[\d,]*\.?\d*")


def final_number(text: str):
    """GSM8K convention: the model's answer is the last number it writes."""
    text = text.split("Question:")[0]
    hits = NUM.findall(text)
    if not hits:
        return None
    return hits[-1].replace(",", "").replace("$", "").rstrip(".")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--mmlu", type=int, default=1000, help="test questions, 0 to skip")
    ap.add_argument("--gsm8k", type=int, default=200, help="test questions, 0 to skip")
    ap.add_argument("--gsm8k-shots", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write results as JSON")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    label = args.model + (f" + {args.adapter}" if args.adapter else "")
    print(f"model    {label}")
    results = {"model": label}

    # ------------------------------------------------------------------ MMLU
    if args.mmlu:
        test = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=args.seed)
        test = test.select(range(min(args.mmlu, len(test))))
        dev = load_dataset("cais/mmlu", "all", split="dev")
        by_subject = {}
        for row in dev:
            by_subject.setdefault(row["subject"], []).append(row)

        # One token per answer letter, so a single logit lookup decides it.
        ids = []
        for L in LETTERS:
            enc = tok(f" {L}", add_special_tokens=False)["input_ids"]
            assert len(enc) == 1, f"' {L}' is not a single token: {enc}"
            ids.append(enc[0])
        ids_t = torch.tensor(ids, device="cuda")

        correct = 0
        per_subject = {}
        with torch.no_grad():
            for i, row in enumerate(test):
                prompt = mmlu_prompt(by_subject[row["subject"]][:5], row)
                enc = tok(prompt, return_tensors="pt").to("cuda")
                logits = model(**enc).logits[0, -1]
                pred = int(torch.argmax(logits[ids_t]))
                hit = pred == row["answer"]
                correct += hit
                s = per_subject.setdefault(row["subject"], [0, 0])
                s[0] += hit
                s[1] += 1
                if (i + 1) % 250 == 0:
                    print(f"  mmlu {i + 1}/{len(test)}  running {correct / (i + 1):.1%}",
                          flush=True)
        acc = correct / len(test)
        print(f"MMLU     {correct}/{len(test)} = {acc:.1%}  (5-shot, letter logits)")
        results["mmlu"] = {"correct": correct, "n": len(test), "acc": acc,
                           "per_subject": {k: v for k, v in sorted(per_subject.items())}}

    # ----------------------------------------------------------------- GSM8K
    if args.gsm8k:
        train = load_dataset("openai/gsm8k", "main", split="train")
        shots = [train[i] for i in range(args.gsm8k_shots)]
        test = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=args.seed)
        test = test.select(range(min(args.gsm8k, len(test))))

        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        correct = 0
        examples = []
        with torch.no_grad():
            for start in range(0, len(test), args.batch):
                rows = [test[j] for j in range(start, min(start + args.batch, len(test)))]
                prompts = [gsm8k_prompt(shots, r["question"]) for r in rows]
                enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
                out = model.generate(**enc, max_new_tokens=256, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
                for r, seq in zip(rows, out):
                    gen = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    got, want = final_number(gen), gold_number(r["answer"])
                    hit = got is not None and got == want
                    correct += hit
                    if len(examples) < 3:
                        examples.append({"q": r["question"][:90], "got": got, "want": want,
                                         "gen": gen.strip()[:200]})
                done = min(start + args.batch, len(test))
                print(f"  gsm8k {done}/{len(test)}  running {correct / done:.1%}", flush=True)
        acc = correct / len(test)
        print(f"GSM8K    {correct}/{len(test)} = {acc:.1%}  ({args.gsm8k_shots}-shot, greedy)")
        results["gsm8k"] = {"correct": correct, "n": len(test), "acc": acc,
                            "examples": examples}

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
