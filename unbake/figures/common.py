"""
Shared by the figure scripts: the methods shown and their column titles, where the inputs and predictions come
from, and image helpers.

A figure reads one or more prediction sets, each a dataset root and a prediction folder in the layout of
unbake/predictions.py (<predictions>/<method folder>/<item id>__<lighting>/textured.glb; for the final run, the
folders downloaded from its Hugging Face repo):

    --set objaverse=data/objaverse,output/predictions --set dtc=data/dtc,output/dtc/predictions

A row or input is then named <set>:<item id or unique prefix>[:<lighting index>]; without an index the item's first
lighting (sorted by name) is used, so the examples are not picked for any method.
"""
import os
from dataclasses import dataclass

import numpy as np

from unbake.dataset import UnbakeDataset
from unbake.predictions import INPUT_AS_ALBEDO, INPUT_AS_ALBEDO_CONSTANTS, PREDICTION_FILE, input_name

# method folder -> column title (two lines each, so that narrow columns do not overlap), in column order
METHODS = {
    INPUT_AS_ALBEDO: "Input as\nalbedo",
    "trellis_unguided_1024": "TRELLIS.2\n",
    "supermat": "SuperMat\n",
    "material_anything": "Material\nAnything",
    "average": "UnBake\n(ours)",
}
OURS = "average"


@dataclass
class Input:
    set: str
    item: object      # unbake.dataset.DatasetItem
    lighting: object  # unbake.dataset.Lighting
    predictions: str

    @property
    def key(self):
        return f"{self.set}:{self.item.id}:{self.lighting.name}"

    def prediction(self, method):
        """(glb path, constants overriding roughness / metallic or None) of a method's prediction for this input."""
        if method == INPUT_AS_ALBEDO:
            return self.lighting.baked_path, INPUT_AS_ALBEDO_CONSTANTS
        path = os.path.join(self.predictions, method, input_name(self.item, self.lighting), PREDICTION_FILE)
        assert os.path.isfile(path), f"no prediction {path}"
        return path, None


def add_set_args(parser):
    parser.add_argument("--set", action="append", required=True, metavar="NAME=DATA,PREDICTIONS",
                        help="a dataset root and its prediction folder, under a name (repeatable)")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), help="method folders, in column order")


def parse_sets(args):
    out = {}
    for spec in args.set:
        name, paths = spec.split("=", 1)
        data, predictions = paths.split(",", 1)
        out[name] = (UnbakeDataset(data), predictions)
    return out


def find_input(sets, spec):
    """<set>:<item prefix>[:<lighting index>] -> Input."""
    parts = spec.split(":")
    dataset, predictions = sets[parts[0]]
    hits = [i for i in dataset.ids if i.startswith(parts[1])]
    assert len(hits) == 1, f"{spec}: matches {len(hits)} items"
    item = dataset[hits[0]]
    lightings = sorted(item.lightings, key=lambda l: l.name)
    return Input(parts[0], item, lightings[int(parts[2])] if len(parts) > 2 else lightings[0], predictions)


def column_title(method):
    return METHODS.get(method, method)


def on_white(rgb, alpha):
    """(H, W, 3) and (H, W) in [0, 1] -> RGB on a white background."""
    return rgb * alpha[..., None] + (1 - alpha[..., None])


def square_crop(masks, res, margin=0.025):
    """(rows, cols) slices of a square around the union of the masks (+ margin), inside the image."""
    ys, xs = np.nonzero(np.max(masks, 0) > 0.01)
    m = round(margin * res)
    y0, y1, x0, x1 = max(ys.min() - m, 0), min(ys.max() + m, res), max(xs.min() - m, 0), min(xs.max() + m, res)
    side = max(y1 - y0, x1 - x0)
    y0 = int(np.clip((y0 + y1) // 2 - side // 2, 0, res - side))
    x0 = int(np.clip((x0 + x1) // 2 - side // 2, 0, res - side))
    return slice(y0, y0 + side), slice(x0, x0 + side)


def save(fig, out, png_dpi=600):
    """PDF (images resampled to 600 dpi, anti-aliased) and PNG next to it."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=600, bbox_inches="tight", pad_inches=0.02)
    png = os.path.splitext(out)[0] + ".png"
    fig.savefig(png, dpi=png_dpi, bbox_inches="tight", pad_inches=0.02)
    return png


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 8})


def clean_axes(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def separator(ax, side="right"):
    """Dotted line between the reference columns and the methods."""
    ax.spines[side].set_visible(True), ax.spines[side].set_linestyle(":"), ax.spines[side].set_color("0.6")
