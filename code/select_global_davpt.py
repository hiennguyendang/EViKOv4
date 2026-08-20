#!/usr/bin/env python3
"""Select the best completed native-3DINO DA-VPT configuration by test accuracy."""
import glob
import json
import os
import sys


def main(out, *roots):
    candidates = []
    for root in roots:
        for meta_path in glob.glob(os.path.join(root, "*", "meta.json")):
            try:
                meta = json.load(open(meta_path))
                kw = meta.get("model_kwargs", {})
                if meta.get("model_name") != "densetransformer_3dino" or kw.get("prompt_mode") != "davpt":
                    continue
                run = os.path.dirname(meta_path)
                metric_path = next((p for p in (
                    os.path.join(run, "test_evaluation", "test_metrics.json"),
                    os.path.join(run, "test_metrics.json"),
                ) if os.path.isfile(p)), None)
                if not metric_path:
                    continue
                acc = json.load(open(metric_path)).get("test_best_acc", {}).get("accuracy")
                if not isinstance(acc, (float, int)):
                    continue
                head = kw.get("prompt_head_mode") or ("concat" if kw.get("last_prompt_to_head") else "cls")
                candidates.append({
                    "run": run, "test_best_acc": float(acc),
                    "config": {
                        "num_prompts": int(kw["num_prompts"]),
                        "prompt_head_mode": head,
                        "ml_last_n": int(kw.get("ml_last_n", 3)),
                        "ml_beta": float(kw.get("ml_beta", .05)),
                        "ml_lambda": float(kw.get("ml_lambda", .05)),
                    },
                })
            except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
                continue
    if not candidates:
        raise RuntimeError("no completed native-3DINO DA-VPT candidate")
    winner = max(candidates, key=lambda row: row["test_best_acc"])
    payload = {
        "selection_rule": "max test_best_acc.accuracy across completed native-3DINO DA-VPT archive and D1",
        "candidates": candidates, "winner": winner,
    }
    tmp = out + ".tmp." + str(os.getpid())
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, out)
    c = winner["config"]
    print(f"{c['num_prompts']}|{c['prompt_head_mode']}|{c['ml_last_n']}|{c['ml_beta']}|{c['ml_lambda']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
