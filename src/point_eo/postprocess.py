"""Output rasters: probabilities, class codes and confidence.

Every class of a class raster has a numeric code. The names and colours of the
codes are stored in the file (colour table, `CLASS_NAMES` band tag and, if the
GDAL Python bindings are installed, a raster attribute table) and next to it.
"""

import csv
import json
import logging
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import matplotlib
import numpy as np
import rasterio as rio
import rasterio.shutil  # ty: ignore[import-not-found]
from matplotlib.colors import to_rgb

logger = logging.getLogger(__name__)

# Codes must fit in uint16 with one value left for nodata
MAX_CODE = 2**16 - 2


class ClassEntry(NamedTuple):
    """A class of the class raster: `name` is the label of the training data,
    `label` what the raster files show (the name unless the table gives one)"""

    code: int
    name: str
    color: tuple[int, int, int]
    label: str


def rgb255(color) -> tuple[int, int, int]:
    """A matplotlib colour as an RGB tuple of 0-255 integers"""
    red, green, blue = (int(255 * channel) for channel in to_rgb(color))
    return red, green, blue


def class_colors(n: int) -> list[tuple[int, int, int]]:
    """RGB colours (0-255) for n classes. Distinct up to 60 classes"""
    colors = [
        rgb255(cmap(i))
        for cmap in map(matplotlib.colormaps.__getitem__, ("tab20", "tab20b", "tab20c"))
        for i in range(cmap.N)
    ]
    if n > len(colors):
        logger.warning("More than %d classes, some colours repeat", len(colors))
    return [colors[i % len(colors)] for i in range(n)]


def label_order(name: str) -> tuple:
    """Sorts numbers by value and before other names"""
    if name.isdecimal():
        return (0, int(name), name)
    return (1, 0, name)


def read_class_table(path: str | Path) -> dict[str, tuple[int, str | None, str | None]]:
    """Reads a CSV with the columns `code,name` and optionally `label` (the
    name shown in the class raster) and `color` (#rrggbb).

    Returns `{name: (code, colour or None, label or None)}`
    """
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"code", "name"} <= set(reader.fieldnames or []):
            raise ValueError(
                f"{path} needs the comma separated columns code and name, "
                f"and has {reader.fieldnames}"
            )
        table = {}
        codes = set()
        for row in reader:
            name, code = row["name"].strip(), int(row["code"])
            if name in table or code in codes:
                raise ValueError(f"{path} has the name {name} or the code {code} twice")
            if not 0 <= code <= MAX_CODE:
                raise ValueError(f"The code {code} in {path} is not 0..{MAX_CODE}")
            table[name] = (
                code,
                (row.get("color") or "").strip() or None,
                (row.get("label") or "").strip() or None,
            )
            codes.add(code)
    return table


def pad_spec(spec: tuple) -> tuple[int, str | None, str | None]:
    """A class table entry `(code, colour[, label])` as `(code, colour, label)`"""
    code, color, *label = spec
    return code, color, label[0] if label else None


def class_entries(names: list[str], class_table=None) -> list[ClassEntry]:
    """Code and colour of every class, in the order of `names`.

    Without a class table the codes are numbered from 1 in sorted order. With
    one (a CSV path or the mapping `read_class_table` returns), codes, colours
    and labels come from it, so that a class keeps its code across models.
    Entries of the mapping may be `(code, colour)` or `(code, colour, label)`.
    """
    if len(set(names)) != len(names):
        raise ValueError(f"Class names are not unique: {names}")
    ordered = sorted(names, key=label_order)
    table: dict[str, tuple[int, str | None, str | None]]
    if class_table is None:
        table = {name: (code, None, None) for code, name in enumerate(ordered, start=1)}
    else:
        given = (
            dict(class_table)
            if isinstance(class_table, Mapping)
            else read_class_table(class_table)
        )
        missing = [name for name in ordered if name not in given]
        if missing:
            raise ValueError(f"Classes missing from the class table: {missing}")
        table = {name: pad_spec(spec) for name, spec in given.items()}

    colors = dict(
        zip(
            sorted(names, key=lambda n: table[n][0]),
            class_colors(len(names)),
            strict=True,
        )
    )
    for name in names:
        color = table[name][1]
        if color is not None:
            colors[name] = rgb255(color)
    return [
        ClassEntry(table[name][0], name, colors[name], table[name][2] or name)
        for name in names
    ]


def quantize(proba: np.ndarray, bit_depth: int = 8) -> np.ndarray:
    """Scales probabilities to 0 .. 2**bit_depth - 2. NaN becomes 2**bit_depth - 1"""
    if bit_depth not in (8, 16):
        raise ValueError(f"bit_depth must be 8 or 16, not {bit_depth}")
    nodata = 2**bit_depth - 1
    scaled = np.where(np.isnan(proba), nodata, np.rint(proba * (nodata - 1)))
    return scaled.astype(f"uint{bit_depth}")


@dataclass
class Product:
    """Format of one of the output rasters"""

    suffix: str
    dtype: str
    nodata: int
    descriptions: list[str]
    scale: float | None = None
    resampling: str = "average"  # of the overviews
    classes: list[ClassEntry] | None = None

    @property
    def entries(self) -> list[ClassEntry]:
        """The classes of a class product"""
        if self.classes is None:
            raise ValueError(f"The product {self.suffix} has no classes")
        return self.classes

    def profile(self, grid: dict) -> dict:
        return dict(
            grid,
            driver="GTiff",
            count=len(self.descriptions),
            dtype=self.dtype,
            nodata=self.nodata,
            tiled=True,
            compress="deflate",
            bigtiff="if_safer",
        )

    def describe(self, dst) -> None:
        for i, name in enumerate(self.descriptions):
            dst.set_band_description(i + 1, name)
        if self.scale is not None:
            dst.scales = [self.scale] * len(self.descriptions)
        if self.classes is not None:
            colormap = {c.code: (*c.color, 255) for c in self.classes}
            colormap[self.nodata] = (0, 0, 0, 0)
            dst.write_colormap(1, colormap)
            names = {c.code: c.label for c in sorted(self.classes)}
            dst.update_tags(1, CLASS_NAMES=json.dumps(names, ensure_ascii=False))


def probability_product(suffix: str, names: list[str], bit_depth: int) -> Product:
    nodata = 2**bit_depth - 1
    return Product(suffix, f"uint{bit_depth}", nodata, names, scale=1 / (nodata - 1))


def class_product(classes: list[ClassEntry]) -> Product:
    dtype = "uint8" if max(c.code for c in classes) < 255 else "uint16"
    return Product(
        "S",
        dtype,
        int(np.iinfo(dtype).max),
        ["class"],
        resampling="mode",
        classes=classes,
    )


def class_array(proba: np.ndarray, valid: np.ndarray, product: Product) -> np.ndarray:
    """Code of the most probable class of a (classes, y, x) array, (1, y, x)"""
    codes = np.array([c.code for c in product.entries], dtype=product.dtype)
    out = np.full(valid.shape, product.nodata, dtype=product.dtype)
    out[valid] = codes[proba[:, valid].argmax(axis=0)]
    return out[None]


def write_attribute_table(path: Path, classes: list[ClassEntry]) -> bool:
    """Needs the GDAL Python bindings, does nothing without them"""
    try:
        from osgeo import gdal
    except ImportError:
        logger.info("No GDAL Python bindings: no raster attribute table is written")
        return False

    with getattr(gdal, "ExceptionMgr", nullcontext)():
        rat = gdal.RasterAttributeTable()
        rat.CreateColumn("Value", gdal.GFT_Integer, gdal.GFU_MinMax)
        rat.CreateColumn("Class", gdal.GFT_String, gdal.GFU_Name)
        for row, entry in enumerate(sorted(classes)):
            rat.SetValueAsInt(row, 0, entry.code)
            rat.SetValueAsString(row, 1, entry.label)
        dataset = gdal.OpenEx(str(path), gdal.OF_RASTER | gdal.OF_UPDATE)
        dataset.GetRasterBand(1).SetDefaultRAT(rat)
        del dataset  # writes the file
    return True


def write_class_files(
    raster: Path, table_path: Path, classes: list[ClassEntry]
) -> None:
    """The class table as CSV (usable as `--class_table`), and a QGIS style with
    the same name as the raster"""
    with Path(table_path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["code", "name", "label", "color"])
        for code, name, color, label in sorted(classes):
            writer.writerow([code, name, label, "#{:02x}{:02x}{:02x}".format(*color)])

    qgis = ET.Element("qgis")
    renderer = ET.SubElement(
        ET.SubElement(qgis, "pipe"),
        "rasterrenderer",
        type="paletted",
        band="1",
        opacity="1",
        alphaBand="-1",
    )
    palette = ET.SubElement(renderer, "colorPalette")
    for code, _name, color, label in sorted(classes):
        ET.SubElement(
            palette,
            "paletteEntry",
            value=str(code),
            label=label,
            color="#{:02x}{:02x}{:02x}".format(*color),
            alpha="255",
        )
    ET.indent(qgis)
    ET.ElementTree(qgis).write(raster.with_suffix(".qml"), encoding="utf-8")


@contextmanager
def cog_writer(
    out_path: Path,
    product: Product,
    grid: dict,
    *,
    temporary_dir: Path | None = None,
    threads: int = 1,
):
    """Dataset to write windows to, a Cloud Optimized GeoTIFF when the block ends.

    Pixels that are not written are nodata. `out_path` is only created if the
    block and the conversion succeed.
    """
    mosaic = (temporary_dir or out_path.parent) / f"{out_path.name}.mosaic.tmp"
    temporary = out_path.with_name(out_path.name + ".tmp")
    # The mosaic is temporary, so the fastest compression
    profile = dict(product.profile(grid), sparse_ok=True, zlevel=1, num_threads=threads)
    try:
        with rio.open(mosaic, "w", **profile) as dst:
            product.describe(dst)
            yield dst
        if product.classes is not None:
            write_attribute_table(mosaic, product.classes)
        rasterio.shutil.copy(
            mosaic,
            temporary,
            driver="COG",
            compress="deflate",
            bigtiff="if_safer",
            overview_resampling=product.resampling,
            num_threads=threads,
        )
        Path(temporary).replace(out_path)
    finally:
        mosaic.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)


def read_label_map(path: str | Path, band_count: int) -> list[str]:
    """Reads the class names, one per line, one for each band"""
    with Path(path).open(encoding="utf-8") as f:
        labels = [line.strip() for line in f.read().splitlines() if line.strip()]
    if len(labels) != band_count:
        raise ValueError(
            f"{path} has {len(labels)} labels, but the raster has {band_count} bands"
        )
    return labels


def set_band_descriptions(filepath: str | Path, bands: list[str]) -> None:
    """Names the bands of a raster, in order. A COG stays a valid GeoTIFF"""
    with rio.open(filepath, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as ds:
        if len(bands) != ds.count:
            raise ValueError(
                f"{len(bands)} descriptions for {ds.count} bands in {filepath}"
            )
        for band, description in enumerate(bands, start=1):
            ds.set_band_description(band, description)


def check_probability_raster(src, path) -> int:
    """Bit depth of a probability raster written by predict"""
    bits = {"uint8": 8, "uint16": 16}.get(src.dtypes[0])
    if (
        bits
        and src.nodata == 2**bits - 1
        and np.allclose(src.scales, 1 / (2**bits - 2))
    ):
        return bits
    raise ValueError(
        f"{path} is not a probability raster of point-eo 0.2.0 or later. "
        "Those of 0.1.x (uint16 without a scale) are not supported: run predict again"
    )


def postprocess_raster(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    labels: list[str] | None = None,
    class_table: str | Path | None = None,
    overwrite: bool = False,
    threads: int = 1,
) -> dict[str, Path]:
    """Class and confidence rasters from a probability raster of predict.

    Writes `<name>_S.tif`, `<name>_M.tif` and the class table, where `<name>`
    is the input name without `_C`. `labels` replace the band descriptions as
    the class names.
    """
    out_dir = Path(output_dir)
    name = Path(input_path).stem.removesuffix("_C")

    with rio.open(input_path) as src:
        bit_depth = check_probability_raster(src, input_path)
        if labels is None:
            labels = list(src.descriptions)
            if not all(labels):
                raise ValueError(
                    f"The bands of {input_path} have no names, give the label map"
                )
        elif len(labels) != src.count:
            raise ValueError(
                f"{len(labels)} labels, but the raster has {src.count} bands"
            )
        classes = class_product(class_entries(labels, class_table))
        confidence = probability_product("M", ["confidence"], bit_depth)
        products = {"class": classes, "confidence": confidence}
        outputs = {k: out_dir / f"{name}_{p.suffix}.tif" for k, p in products.items()}
        existing = [str(path) for path in outputs.values() if path.exists()]
        if existing and not overwrite:
            raise FileExistsError(
                f"{', '.join(existing)} already exists. Use overwrite (--overwrite)"
            )
        out_dir.mkdir(parents=True, exist_ok=True)

        grid = dict(
            crs=src.crs, transform=src.transform, width=src.width, height=src.height
        )
        with (
            cog_writer(outputs["class"], classes, grid, threads=threads) as class_dst,
            cog_writer(
                outputs["confidence"], confidence, grid, threads=threads
            ) as confidence_dst,
        ):
            for _, window in src.block_windows(1):
                data = src.read(window=window)
                valid = ~(data == src.nodata).all(axis=0)
                class_dst.write(class_array(data, valid, classes), window=window)
                maximum = np.where(valid, data.max(axis=0), src.nodata)
                confidence_dst.write(maximum.astype(data.dtype), 1, window=window)

    write_class_files(
        outputs["class"], out_dir / f"{name}_classes.csv", classes.entries
    )
    return outputs
