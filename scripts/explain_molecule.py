"""Draw a seed-averaged integrated-gradients heatmap for one molecule and one label.

Usage:
    uv run python scripts/explain_molecule.py "<SMILES>" bitter
    uv run python scripts/explain_molecule.py "<SMILES>" sweet --model gin --seeds 2

Loads ``data/processed/checkpoints/<model>_seed<k>.pt`` for every requested seed
(written by ``scripts/run_gnn.py``; default seeds 0-4), attributes the label's
logit to atoms with each checkpoint, averages the per-atom scores and writes a
PNG of the mean to ``data/processed/heatmaps/<model>_seeds<ks>_<label>_<hash>.png``
(gitignored, like all of ``data/``). One seed's attributions can be an accident
of that run, so a single-seed heatmap needs ``--seeds k`` explicitly.

With ``--with-std`` (needs at least two seeds) a second PNG, ``<name>_std.png``,
draws the per-atom seed standard deviation: white = the seeds agree, red = they
disagree. Read it next to the mean: a strongly coloured atom in the mean map
that is also red in the std map is not a consensus.
"""

import argparse
import hashlib
from pathlib import Path

import torch

from tantalus.data import LABELS, PROCESSED_DIR
from tantalus.explain import average_attributions, draw_attributions
from tantalus.models.gnn import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("smiles")
    parser.add_argument("label", choices=LABELS)
    parser.add_argument("--model", default="gin")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--out", help="PNG path (default: data/processed/heatmaps/)")
    parser.add_argument(
        "--with-std",
        action="store_true",
        help="also write <name>_std.png with the per-atom seed std (>= 2 seeds)",
    )
    args = parser.parse_args()
    if args.with_std and len(args.seeds) < 2:
        raise SystemExit("--with-std needs at least two seeds")

    ckpt_dir = PROCESSED_DIR / "checkpoints"
    paths = [ckpt_dir / f"{args.model}_seed{seed}.pt" for seed in args.seeds]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(
            f"missing checkpoints (run scripts/run_gnn.py first): {missing}"
        )
    models = [load_checkpoint(p)[0] for p in paths]

    result = average_attributions(models, args.smiles, args.label, args.steps)
    if result is None:
        raise SystemExit(f"could not parse SMILES {args.smiles!r}")
    mean, std, max_delta = result

    png = draw_attributions(args.smiles, mean)
    seed_tag = "".join(str(s) for s in args.seeds)
    if args.out:
        out = Path(args.out)
    else:
        out_dir = PROCESSED_DIR / "heatmaps"
        out_dir.mkdir(parents=True, exist_ok=True)
        # SMILES contain '/', '\\', '#', so name the file by a short hash instead.
        tag = hashlib.md5(args.smiles.encode()).hexdigest()[:8]
        out = out_dir / f"{args.model}_seeds{seed_tag}_{args.label}_{tag}.png"
    out.write_bytes(png)

    print(
        f"{len(models)} seed(s); mean sum of atom scores ({args.label} logit): "
        f"{mean.sum().item():+.3f}, largest completeness gap {max_delta:.4f}"
    )
    top = int(torch.argmax(mean))
    print(
        f"top atom: {top} (mean {mean[top].item():+.3f} +/- {std[top].item():.3f} "
        f"across seeds); largest per-atom seed std {std.max().item():.3f}"
    )
    print(f"wrote {out}")

    if args.with_std:
        # std >= 0, so on the symmetric red/blue scale it only uses white -> red.
        std_out = out.with_name(f"{out.stem}_std{out.suffix}")
        std_out.write_bytes(draw_attributions(args.smiles, std))
        print(f"wrote {std_out} (red = seeds disagree on that atom)")


if __name__ == "__main__":
    main()
