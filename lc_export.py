import argparse
from pathlib import Path

import numpy as np
from osgeo import gdal


def export_geotiff(samples_path: Path, predictions_path: Path, output_path: Path) -> None:
    samples = np.load(samples_path)
    color_table_rgba = samples["color_table_rgba"]
    rat_names = samples["rat_names"]

    preds = np.load(predictions_path)
    predictions = preds["predictions"]
    gdal_transform = tuple(float(x) for x in preds["gdal_transform"])
    crs_wkt = str(preds["crs_wkt"])

    color_table = gdal.ColorTable()
    for i, entry in enumerate(color_table_rgba):
        color_table.SetColorEntry(i, tuple(int(v) for v in entry))

    height, width = predictions.shape

    driver = gdal.GetDriverByName("GTiff")
    dst_ds = driver.Create(
        str(output_path),
        width,
        height,
        1,
        gdal.GDT_Byte,
        options=["COMPRESS=LZW", "TILED=YES"],
    )
    dst_ds.SetProjection(crs_wkt)
    dst_ds.SetGeoTransform(gdal_transform)

    band = dst_ds.GetRasterBand(1)
    band.SetColorTable(color_table)
    band.SetColorInterpretation(gdal.GCI_PaletteIndex)

    if len(rat_names) > 0:
        # SetCategoryNames is what QGIS reads for paletted raster labels
        band.SetCategoryNames([str(n) for n in rat_names])
        # also write a RAT for other consumers
        rat = gdal.RasterAttributeTable()
        rat.CreateColumn("Value", gdal.GFT_Integer, gdal.GFU_MinMax)
        rat.CreateColumn("Class_Name", gdal.GFT_String, gdal.GFU_Name)
        rat.SetRowCount(len(rat_names))
        for i, name in enumerate(rat_names):
            rat.SetValueAsInt(i, 0, i)
            rat.SetValueAsString(i, 1, str(name))
        band.SetDefaultRAT(rat)

    band.WriteArray(np.where(predictions >= 0, predictions, 0).astype(np.uint8), 0, 0)
    band.FlushCache()
    dst_ds = None
    print(f"Written {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, required=True, dest="samples_path",
                        help="Path to .npz from lc_preprocess.py (for color table)")
    parser.add_argument("--predictions", type=Path, required=True, dest="predictions_path",
                        help="Path to .npz from lc_inference.py")
    parser.add_argument("--output", type=Path, required=True, dest="output_path",
                        help="Path for output GeoTIFF")
    args = parser.parse_args()
    export_geotiff(args.samples_path, args.predictions_path, args.output_path)


if __name__ == "__main__":
    main()
