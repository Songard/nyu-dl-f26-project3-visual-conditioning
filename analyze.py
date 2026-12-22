"""Rebuild report tables and pixel diagnostics from the bundled observations."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
PAIRS = {"hallway": "Hallway", "parking": "Parking lot", "walk1": "Walk 1", "walk2": "Walk 2"}
LAYERS = ("all", "none", "first4", "last4")
STEPS = (1, 30, 51, 55, 60)


def read(name, keys):
    by_key = {}
    with (DATA / (name + ".csv")).open(newline="") as file:
        for row in csv.DictReader(file):
            key = tuple(row[k] for k in keys)
            if key in by_key:
                raise ValueError(f"Duplicate key in {name}: {key}")
            by_key[key] = row
    return by_key


def earlier():
    rows = read("earlier", ("clip", "condition"))
    later = read("conditioning", ("clip", "condition"))
    assert rows.keys() == later.keys()
    table = {}
    for clip, label in PAIRS.items():
        for arm in ("render", "zero"):
            for key in ("steps", "seed"):
                assert rows[clip,arm][key] == later[clip,arm][key]
        table[label] = [float(rows[clip,arm][score]) for score in ("psnr", "lpips")
                        for arm in ("zero", "render")]
    table["Mean"] = list(map(mean, zip(*table.values())))
    return table


def pairs():
    scores = read("conditioning", ("clip", "condition"))
    frames = read("rgb_means", ("clip", "condition", "frame"))
    assert len(scores) == 8 and len(frames) == 8 * 32
    table = {}
    for clip, label in PAIRS.items():
        zero, render = (scores[clip, arm] for arm in ("zero", "render"))
        assert zero["seed"] == render["seed"] and zero["steps"] == render["steps"] == "30"
        values = [float(r[k]) for k in ("psnr", "lpips") for r in (zero, render)]
        # MSE after centering = MSE minus the mean squared per-frame channel bias.
        for arm, psnr in zip(("zero", "render"), values[:2]):
            errors = []
            for t in range(1, 33):
                row = frames[clip, arm, str(t)]
                truth = frames[clip, "render", str(t)]
                for color in "rgb":
                    assert row["true_" + color] == truth["true_" + color]
                    errors.append(float(row["pred_" + color]) - float(row["true_" + color]))
            residual = 255**2 * 10**(-psnr/10) - mean(e*e for e in errors)
            values.append(10*math.log10(255**2/residual))
        table[label] = values
    table["Mean"] = list(map(mean, zip(*table.values())))
    return table


def block_means(filename, size):
    with Image.open(DATA / "frames" / (filename + ".png")) as image:
        assert image.size == (832, 480) and image.mode in ("RGB", "RGBA")
        x = np.asarray(image, dtype=np.float64)[:, :, :3]
    return x.reshape(480//size, size, 832//size, size, 3).mean(axis=(1, 3))


def probe(size=16):
    # Compare a single clean-frame estimate at the same noisy state. No rerolling.
    scores = read("blocks", ("step", "corrections"))
    assert len(scores) == len(STEPS)*len(LAYERS)
    gt = block_means("probe_truth", size)
    rows = {}
    for step in STEPS:
        arms = [scores[str(step), key] for key in LAYERS]
        assert len({r["sigma"] for r in arms}) == 1
        panels = [block_means(f"step{step:03d}_{key}", size) for key in LAYERS]
        rows[str(step)] = [float(np.abs(img-gt).mean()) for img in panels]
    return rows


def adaptation():
    scores = read("adaptation", ("clip", "updates", "arm"))
    assert len(scores) == 21
    all_clips = {}
    for clip in ("park", "street", "roof"):
        start = scores[clip, "0", "start"]
        rows = {}
        for u in ("32", "128", "256"):
            arms = [start, scores[clip, u, "base"], scores[clip, u, "lora"]]
            assert {r["steps"] for r in arms} == {"60"} and len({r["seed"] for r in arms}) == 1
            rows[u] = [float(r[k]) for k in ("psnr", "lpips") for r in arms]
        all_clips[clip] = rows
    return all_clips


def latex(file, table, decimals):
    lines = []
    for label, row in table.items():
        assert len(row) == len(decimals)
        cells = [f"{v:.{n}f}" for v, n in zip(row, decimals)]
        lines.append(("\\midrule\n" if label == "Mean" else "") +
                     " & ".join([label] + cells) + r" \\")
    (OUT / (file + ".tex")).write_text("\n".join(lines) + "\n", encoding="ascii")


def main():
    OUT.mkdir(exist_ok=True)
    a, b, c = pairs(), probe(), adaptation()
    first = earlier()
    old_zero, old_render, _, _ = first["Mean"]
    print(f"At 2,000 updates: {old_render-old_zero:+.4f} dB")
    latex("earlier", first, [2, 2, 3, 3])
    latex("input", a, [2, 2, 3, 3, 2, 2])
    latex("probe", b, [2]*4)
    latex("adapt", {k.title(): c[k]["256"] for k in ("park", "street")}, [2]*3+[4]*3)
    p, q, u, v, s, t = a["Mean"]
    print(f"Rendering: {q-p:+.4f} dB; LPIPS {v-u:+.5f}; centered gain {t-s:+.4f} dB")
    print(f"Improved on both: {sum(x[1]>x[0] and x[3]<x[2] for k,x in a.items() if k!='Mean')}/4")
    print("Step / frame 32 tile MAE (all, none, first four only, last four only)")
    for step, row in b.items():
        print(step, *(f"{x:.2f}" for x in row))
    deltas = {}
    for update in ("32", "128", "256"):
        changes = [np.subtract(c[k][update][2::3], c[k][update][1::3]) for k in c]
        main_pair = np.mean(changes[:2], axis=0)
        with_proxy = np.mean(changes, axis=0)
        deltas[update] = {"park_street": main_pair.tolist(), "including_roof": with_proxy.tolist()}
        print(f"+{update}: LoRA - base, PSNR {main_pair[0]:+.4f}, LPIPS {main_pair[1]:+.5f}; "
              f"including roof, LPIPS {with_proxy[1]:+.5f}")
    report = {"earlier": first, "input": a, "probe": {str(k): probe(k) for k in (8,16,32)},
              "adaptation": c, "lora_minus_base": deltas}
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
