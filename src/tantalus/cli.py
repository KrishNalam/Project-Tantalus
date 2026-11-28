"""Command-line predictor: ``uv run tantalus "<SMILES>"``.

A third front end on :class:`tantalus.predict.Ensemble`, next to the FastAPI
endpoint and the Gradio page. It prints the same information as both: the
canonical SMILES, mean probability and seed spread per label, whether the
label is validated on the scaffold split, and the applicability-domain check.
Optionally it writes the seed-averaged attribution heatmap to a PNG.
"""

import argparse
import sys
from pathlib import Path

from tantalus.data import LABELS
from tantalus.predict import HEADLINE_LABELS, Ensemble, Prediction


def format_prediction(pred: Prediction) -> str:
    """Render a prediction as a plain-text table for the terminal."""
    lines = [
        f"canonical SMILES: {pred.canonical_smiles}",
        "",
        f"{'label':<10} {'prob':>6} {'± std':>7}  validated",
    ]
    for label in LABELS:
        validated = "yes" if label in HEADLINE_LABELS else "no (random split only)"
        lines.append(
            f"{label:<10} {pred.mean[label]:>6.3f} {pred.std[label]:>7.3f}  {validated}"
        )
    domain = pred.domain
    lines += [
        "",
        (
            f"nearest training molecule: {domain.nearest_smiles} "
            f"(Tanimoto {domain.nearest_similarity:.2f})"
        ),
    ]
    if not domain.in_domain:
        lines.append(
            "WARNING: outside the applicability domain; "
            "these probabilities are not trustworthy."
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``tantalus`` console script. Returns the exit code."""
    parser = argparse.ArgumentParser(
        prog="tantalus", description="Predict the taste of a molecule from SMILES."
    )
    parser.add_argument("smiles", help="molecule as a SMILES string (quote it)")
    parser.add_argument(
        "--model", default="gin", help="checkpoint prefix (default gin)"
    )
    parser.add_argument(
        "--explain", choices=LABELS, help="label to explain (default: most likely)"
    )
    parser.add_argument(
        "--heatmap", type=Path, help="write the attribution heatmap PNG here"
    )
    args = parser.parse_args(argv)

    try:
        ensemble = Ensemble(model=args.model)
    except FileNotFoundError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    pred = ensemble.predict(args.smiles, label=args.explain)
    if pred is None:
        print(f"error: could not parse SMILES {args.smiles!r}", file=sys.stderr)
        return 2

    print(format_prediction(pred))
    if args.heatmap is not None:
        args.heatmap.write_bytes(pred.attribution_png)
        print(
            f"\nheatmap for {pred.explained_label} -> {args.heatmap} "
            f"(completeness gap {pred.attribution_delta:.2f})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
