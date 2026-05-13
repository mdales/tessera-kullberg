import argparse
from pathlib import Path

import numpy as np
from pyproj import Transformer
import yirgacheffe as yg

KULLBERG_BOUNDS = [16.918, 63.725, 17.122, 63.815]
RANDOM_SEED = 42
WGS84 = "epsg:4326"

SAMPLE_FRACTION = 0.001
MIN_SAMPLES = 3

def preprocess(nmd_path: Path, output_path: Path, geo_path: Path | None = None) -> None:
    with yg.read_raster(nmd_path) as nmd:
        unprojected_bbox = yg.Area(
            left=KULLBERG_BOUNDS[0], bottom=KULLBERG_BOUNDS[1],
            right=KULLBERG_BOUNDS[2], top=KULLBERG_BOUNDS[3],
            projection=yg.MapProjection(WGS84, 0.001, -0.001))
        projected_bbox = unprojected_bbox.reproject(nmd.projection)
        nmd_kullberg = nmd.as_area(projected_bbox)
        dims = nmd_kullberg.dimensions
        lcc_kullberg = nmd_kullberg.read_array(0, 0, dims[0], dims[1])

        # Extract colour table and class labels before the dataset closes
        from osgeo import gdal
        nmd_band = nmd._dataset.GetRasterBand(1)
        color_table = nmd_band.GetColorTable()
        n_colors = color_table.GetCount()
        color_table_rgba = np.array(
            [color_table.GetColorEntry(i) for i in range(n_colors)],
            dtype=np.uint8,
        )
        # GetCategoryNames() is what QGIS reads for paletted raster labels;
        # fall back to the NMD RAT "Klass" column if absent.
        rat_names = np.array([], dtype=str)
        cat_names = nmd_band.GetCategoryNames()
        if cat_names:
            rat_names = np.array(cat_names)
        else:
            rat = nmd_band.GetDefaultRAT()
            if rat is not None:
                name_col = next(
                    (i for i in range(rat.GetColumnCount()) if rat.GetNameOfCol(i) == "Klass"),
                    -1,
                )
                if name_col >= 0:
                    def _decode_rat_string(s):
                        # GDAL may return non-UTF-8 bytes via surrogateescape; round-trip
                        # back through latin-1 to get proper Unicode codepoints.
                        try:
                            return s.encode("utf-8", errors="surrogateescape").decode("latin-1")
                        except (UnicodeEncodeError, UnicodeDecodeError):
                            return s
                    rat_names = np.array(
                        [_decode_rat_string(rat.GetValueAsString(row, name_col))
                         for row in range(rat.GetRowCount())]
                    )

    rng = np.random.default_rng(RANDOM_SEED)

    unique, counts = np.unique(lcc_kullberg, return_counts=True)

    # remove nodata
    valid = unique != 0
    unique, counts = unique[valid], counts[valid]

    # rarest class sets the fraction
    rarest_count = counts.min()
    fraction = max(MIN_SAMPLES, rarest_count) / rarest_count  # =1.0 if rarest >= MIN_SAMPLES
    # restate as: what fraction of rarest do we want?
    sample_fraction = MIN_SAMPLES / rarest_count  # fraction to apply to all classes

    all_rows, all_cols = [], []

    for class_id, class_count in zip(unique, counts):
        n_samples = max(MIN_SAMPLES, int(class_count * sample_fraction))
        # n_samples is now capped naturally since rarest class gives exactly MIN_SAMPLES
        # and all others scale up proportionally

        class_rows, class_cols = np.where(lcc_kullberg == class_id)

        if n_samples >= class_count:
            all_rows.append(class_rows)
            all_cols.append(class_cols)
        else:
            chosen = rng.choice(class_count, size=n_samples, replace=False)
            all_rows.append(class_rows[chosen])
            all_cols.append(class_cols[chosen])

        rows = np.concatenate(all_rows)
        cols = np.concatenate(all_cols)
        raw_lcc_samples = lcc_kullberg[rows, cols]
        print(f"Samples: {len(raw_lcc_samples)}")

    projected_cols = [projected_bbox.left + (x * projected_bbox.projection.xstep) for x in cols]
    projected_rows = [projected_bbox.top + (y * projected_bbox.projection.ystep) for y in rows]

    transformer = Transformer.from_crs("EPSG:3006", "EPSG:4326", always_xy=True)
    lons, lats = transformer.transform(projected_cols, projected_rows)

    np.savez(
        output_path,
        coords_lon=np.array(lons),
        coords_lat=np.array(lats),
        raw_lcc_samples=raw_lcc_samples,
        color_table_rgba=color_table_rgba,
        rat_names=rat_names,
    )
    print(f"Saved samples to {output_path}")

    if geo_path is not None:
        _write_samples_geo(geo_path, lons, lats, raw_lcc_samples)
        print(f"Saved sample locations to {geo_path}")


def _write_samples_geo(geo_path: Path, lons, lats, values) -> None:
    from osgeo import ogr, osr

    driver_name = "GPKG" if str(geo_path).endswith(".gpkg") else "GeoJSON"
    drv = ogr.GetDriverByName(driver_name)
    if geo_path.exists():
        drv.DeleteDataSource(str(geo_path))
    ds = drv.CreateDataSource(str(geo_path))

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    layer = ds.CreateLayer("samples", srs=srs, geom_type=ogr.wkbPoint)
    layer.CreateField(ogr.FieldDefn("lcc_value", ogr.OFTInteger))

    defn = layer.GetLayerDefn()
    for lon, lat, val in zip(lons, lats, values):
        feat = ogr.Feature(defn)
        pt = ogr.Geometry(ogr.wkbPoint)
        pt.AddPoint(float(lon), float(lat))
        feat.SetGeometry(pt)
        feat.SetField("lcc_value", int(val))
        layer.CreateFeature(feat)

    ds = None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nmd", type=Path, required=True, dest="nmd_path",
                        help="Path to NMD raster")
    parser.add_argument("--output", type=Path, required=True, dest="output_path",
                        help="Path for output .npz file")
    parser.add_argument("--samples-geo", type=Path, default=None, dest="geo_path",
                        help="Optional path to write sample points (.geojson or .gpkg)")
    args = parser.parse_args()
    preprocess(args.nmd_path, args.output_path, args.geo_path)


if __name__ == "__main__":
    main()
