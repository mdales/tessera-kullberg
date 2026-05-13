import argparse
from pathlib import Path

import numpy as np
from geotessera import GeoTessera
from sklearn.neighbors import KNeighborsClassifier

KULLBERG_BOUNDS = [16.918, 63.725, 17.122, 63.815]
YEAR = 2025

gt = GeoTessera()


def run_inference(samples_path: Path, output_path: Path, k: int) -> None:
    data = np.load(samples_path)
    coords_lon = data["coords_lon"]
    coords_lat = data["coords_lat"]
    raw_lcc_samples = data["raw_lcc_samples"]

    coords = list(zip(coords_lon.tolist(), coords_lat.tolist()))
    embeddings = gt.sample_embeddings_at_points(coords, year=YEAR)

    effective_k = min(k, len(embeddings))
    clf = KNeighborsClassifier(n_neighbors=effective_k, weights="distance")
    clf.fit(embeddings, raw_lcc_samples)
    train_acc = clf.score(embeddings, raw_lcc_samples)
    print(f"Training accuracy: {train_acc:.1%}")

    mosaic, transform, crs = gt.fetch_mosaic_for_region(KULLBERG_BOUNDS, year=YEAR, target_crs="epsg:3006")
    height, width, n_bands = mosaic.shape
    print(f"Mosaic: {height} x {width} pixels, {n_bands} bands")

    pixels = mosaic.reshape(-1, n_bands)
    # rasterio.merge fills uncovered edge areas with 0.0 (not NaN), so exclude both
    valid_mask = ~np.isnan(pixels).any(axis=1) & ~np.all(pixels == 0.0, axis=1)
    predictions = np.full(len(pixels), -1, dtype=np.int8)
    valid_indices = np.where(valid_mask)[0]

    batch_size = 50_000
    for start in range(0, len(valid_indices), batch_size):
        batch_idx = valid_indices[start : start + batch_size]
        predictions[batch_idx] = clf.predict(pixels[batch_idx])

    predictions = predictions.reshape(height, width)
    print(f"Classified: {int((predictions >= 0).sum())} of {height * width} pixels")
    print(f"Range: {np.min(predictions)} to {np.max(predictions)}, dtype: {predictions.dtype}")

    np.savez(
        output_path,
        predictions=predictions,
        gdal_transform=np.array(transform.to_gdal()),
        crs_wkt=np.array(str(crs)),
    )
    print(f"Saved predictions to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True, dest="samples_path",
                        help="Path to .npz from lc_preprocess.py")
    parser.add_argument("--output", type=Path, required=True, dest="output_path",
                        help="Path for output .npz file")
    parser.add_argument("--k", type=int, required=True, dest="k",
                        help="kNN value")
    args = parser.parse_args()
    run_inference(args.samples_path, args.output_path, args.k)


if __name__ == "__main__":
    main()
