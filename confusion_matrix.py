import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yirgacheffe as yg
from sklearn.metrics import confusion_matrix

def plot_confusion_heatmap(reference, predicted, class_labels, title=""):
    # flatten spatial arrays to 1D, masking nodata
    mask = (reference != 0) & ~np.isnan(predicted)
    ref_flat = reference[mask]
    pred_flat = predicted[mask]

    classes = sorted(class_labels.keys())
    labels = [class_labels[c] for c in classes]

    cm = confusion_matrix(ref_flat, pred_flat, labels=classes, normalize='true')
    # normalize='true' gives row-normalised (recall per class)
    # so diagonal = per-class accuracy, deviations show confusion

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=labels,
        yticklabels=labels,
        vmin=0, vmax=1,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Reference (NMD)")
    ax.set_title(title)
    plt.tight_layout()
    return fig

def wrapper(
    reference_path: Path,
    experiment_path: Path,
    label: str,
    output_path: Path,
) -> None:
    with (
        yg.read_raster(reference_path) as reference,
        yg.read_raster(experiment_path) as experiment,
    ):
        assert reference.projection == experiment.projection
        clipped_reference = reference.as_area(experiment.area)

        raw_ref = clipped_reference.read_array(0, 0, reference.dimensions[0], reference.dimensions[1])
        raw_exp = experiment.read_array(0, 0, reference.dimensions[0], reference.dimensions[1])

        unique_ids = reference.unique()
        class_labels = {int(i): str(int(i)) for i in unique_ids}

        fig = plot_confusion_heatmap(raw_ref.ravel(), raw_exp.ravel(), class_labels, label)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True, dest="reference_path",
                        help="Path to reference raster")
    parser.add_argument("--experiment", type=Path, required=True, dest="experiment_path",
                        help="Path to experiment raster")
    parser.add_argument("--title", type=str, required=True, dest="title")
    parser.add_argument("--output", type=Path, required=True, dest="output_path",
                        help="Path for output graph file")
    args = parser.parse_args()
    wrapper(args.reference_path, args.experiment_path, args.title, args.output_path)


if __name__ == "__main__":
    main()
