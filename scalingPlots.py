#!/usr/bin/env python

import os
import ast
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")  # no GUI backend needed, we only save files
import matplotlib.pyplot as plt

from helpers_style import LINESTYLES, get_label, make_pads, save_fig

scale_N = {
    "4-vector MDN": ["/sps/atlas/r/rles/brown_models/full_relvec_MDN/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N10000_E256/arguments.txt"],
    "4-vector FM": ["/sps/atlas/r/rles/brown_models/full_relvec_FM/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_FM_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_FM_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_FM_N10000_E256/arguments.txt"],
    "4-vector VQ-VAE": ["/sps/atlas/r/rles/brown_models/full_relvec_VQVAE/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_VQVAE_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_VQVAE_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_VQVAE_N10000_E256/arguments.txt"],
    "Lund-tree MDN": ["/sps/atlas/r/rles/brown_models/full_lundtree_MDN/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_MDN_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_MDN_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_MDN_N10000_E256/arguments.txt"],
    "Lund-tree FM": ["/sps/atlas/r/rles/brown_models/full_lundtree_FM/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_FM_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_FM_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_FM_N10000_E256/arguments.txt"],
    "Lund-tree VQ-VAE": ["/sps/atlas/r/rles/brown_models/full_lundtree_VQVAE/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_VQVAE_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_VQVAE_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_VQVAE_N10000_E256/arguments.txt"],
}
scale_E = {
    "4-vector MDN": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E64/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E128/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E512/arguments.txt"],
    "4-vector FM": ["/sps/atlas/r/rles/brown_models/scale_relvec_FM_N1000000_E64/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_FM_N1000000_E128/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_FM_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_FM_N1000000_E512/arguments.txt"],
    "4-vector VQ-VAE": ["/sps/atlas/r/rles/brown_models/scale_relvec_VQVAE_N1000000_E64/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_VQVAE_N1000000_E128/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_VQVAE_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_VQVAE_N1000000_E512/arguments.txt"],
    "Lund-tree MDN": ["/sps/atlas/r/rles/brown_models/scale_lundtree_MDN_N1000000_E64/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_MDN_N1000000_E128/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_MDN_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_MDN_N1000000_E512/arguments.txt"],
    "Lund-tree FM": ["/sps/atlas/r/rles/brown_models/scale_lundtree_FM_N1000000_E64/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_FM_N1000000_E128/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_FM_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_FM_N1000000_E512/arguments.txt"],
    "Lund-tree VQ-VAE": ["/sps/atlas/r/rles/brown_models/scale_lundtree_VQVAE_N1000000_E64/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_VQVAE_N1000000_E128/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_VQVAE_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_VQVAE_N1000000_E512/arguments.txt"],
}

metrics=["best_loss", 
        "EEC_JSD", "E3C_JSD", 
        "lund_primary_ratio_JSD", "lund_full_ratio_JSD", 
        "highlevel_metrics_multiplicity_JSD", "highlevel_metrics_log_m2_pt2_JSD", "highlevel_metrics_jet_pt_JSD", "highlevel_metrics_tau21_JSD",
        "projection_lund_primary_c2st_AUC","projection_lund_full_c2st_AUC","projection_4vec_c2st_AUC",
        "lund_primary_ratio_frac_outside", "lund_full_ratio_frac_outside"
        ]

frames = [
    {"x": "train_N",
     "y": metrics,
     "inputs": scale_N,
     "xscale":"log",
     "yscale":"log",
     "loss_treatment":"scale",
     "name": "N",
     },

#    {"x": "model_paramaters",
#     "y": metrics,
#     "inputs": scale_E,
#     "name": "param",
#     "xscale":"log",
#     "yscale":"log",
#     },

#    {"x": "flop_history",
#     "y": "train_losses",
#     "inputs": {
#         "N=1e8": ["/sps/atlas/r/rles/brown_models/full_relvec_MDN/arguments.txt"], 
#         "N=1e7": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E256/arguments.txt"],
#         "N=1e6": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N100000_E256/arguments.txt"], 
#         "N=1e5": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N10000_E256/arguments.txt"],
#        },
#     "xscale":"log",
#     "yscale":"linear",
#     "loss_treatment":"raw",
#     "name": "compute_N",
#     },
#
#    {"x": "flop_history",
#     "y": "train_losses",
#     "inputs": {
#        "Embed=64": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E64/arguments.txt"],
#        "Embed=128": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E128/arguments.txt"], 
#        "Embed=256": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E256/arguments.txt"], 
#        "Embed=512": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E512/arguments.txt"],
#        },
#     "xscale":"log",
#     "yscale":"linear",
#     "loss_treatment":"raw",
#     "name": "compute_embed",
#     },

     {"x": "flop_history",
     "y": "train_losses",
     "inputs": [
       {
         "N=1e5": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N10000_E256/arguments.txt"],
         "N=1e6": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N100000_E256/arguments.txt"],
         "N=1e7": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E256/arguments.txt"],
         "N=1e8": ["/sps/atlas/r/rles/brown_models/full_relvec_MDN/arguments.txt"],
       },
       {
         "N=1e5": ["/sps/atlas/r/rles/brown_models/scale_lundtree_MDN_N10000_E256/arguments.txt"],
         "N=1e6": ["/sps/atlas/r/rles/brown_models/scale_lundtree_MDN_N100000_E256/arguments.txt"],
         "N=1e7": ["/sps/atlas/r/rles/brown_models/scale_lundtree_MDN_N1000000_E256/arguments.txt"],
         "N=1e8": ["/sps/atlas/r/rles/brown_models/full_lundtree_MDN/arguments.txt"],
       },
     ],
     "input_labels": ["4-vector MDN", "Lund-tree MDN"],
     "xscale":"log",
     "yscale":"linear",
     "loss_treatment":"raw",
     "name": "compute_N_compare",
     },
]
'''
frames=[
    {"x": "flop_history",
     "y": "train_losses",
     "inputs": [
       {
         "N=1e8": ["/sps/atlas/r/rles/brown_models/full_relvec_MDN/arguments.txt"],
         "N=1e7": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E256/arguments.txt"],
         "N=1e6": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N100000_E256/arguments.txt"],
         "N=1e5": ["/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N10000_E256/arguments.txt"],
       },
       {
         "N=1e8": ["/sps/atlas/r/rles/brown_models_holdDec8/full_relvec_MDN/arguments.txt"],
         "N=1e7": ["/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_MDN_N1000000_E256/arguments.txt"],
         "N=1e6": ["/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_MDN_N100000_E256/arguments.txt"],
         "N=1e5": ["/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_MDN_N10000_E256/arguments.txt"],
       },
       {
         "N=1e8": ["/sps/atlas/r/rles/brown_models/full_relvec_FM/arguments.txt"],
         "N=1e7": ["/sps/atlas/r/rles/brown_models/scale_relvec_FM_N1000000_E256/arguments.txt"],
         "N=1e6": ["/sps/atlas/r/rles/brown_models/scale_relvec_FM_N100000_E256/arguments.txt"],
         "N=1e5": ["/sps/atlas/r/rles/brown_models/scale_relvec_FM_N10000_E256/arguments.txt"],
       },
       {
         "N=1e8": ["/sps/atlas/r/rles/brown_models_holdDec8/full_relvec_FM/arguments.txt"],
         "N=1e7": ["/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_FM_N1000000_E256/arguments.txt"],
         "N=1e6": ["/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_FM_N100000_E256/arguments.txt"],
         "N=1e5": ["/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_FM_N10000_E256/arguments.txt"],
       },
     ],
     "input_labels": ["new MDN","old MDN", "new FM", "old FM"],
     "xscale":"log",
     "yscale":"linear",
     "loss_treatment":"raw",
     "name": "temp",
     },
]

frames=[
    {"x": "train_N",
     "y": metrics,
     "inputs": {
         "new MDN": ["/sps/atlas/r/rles/brown_models/full_relvec_MDN/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_MDN_N10000_E256/arguments.txt"],
         "new FM": ["/sps/atlas/r/rles/brown_models/full_relvec_FM/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_FM_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_FM_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_relvec_FM_N10000_E256/arguments.txt"],
         "old MDN": ["/sps/atlas/r/rles/brown_models_holdDec8/full_relvec_MDN/arguments.txt", "/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_MDN_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_MDN_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_MDN_N10000_E256/arguments.txt"],
         "old FM": ["/sps/atlas/r/rles/brown_models_holdDec8/full_relvec_FM/arguments.txt", "/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_FM_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_FM_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models_holdDec8/scale_relvec_FM_N10000_E256/arguments.txt"],
         #"new VQVAE": ["/sps/atlas/r/rles/brown_models/full_lundtree_VQVAE/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_VQVAE_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_VQVAE_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models/scale_lundtree_VQVAE_N10000_E256/arguments.txt"],
         #"old VQVAE": ["/sps/atlas/r/rles/brown_models_holdDec8/full_lundtree_VQVAE/arguments.txt", "/sps/atlas/r/rles/brown_models_holdDec8/scale_lundtree_VQVAE_N1000000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models_holdDec8/scale_lundtree_VQVAE_N100000_E256/arguments.txt", "/sps/atlas/r/rles/brown_models_holdDec8/scale_lundtree_VQVAE_N10000_E256/arguments.txt"],
         },
     "xscale":"log",
     "yscale":"log",
     "loss_treatment":"scale",
     "name": "N",
     },
]
'''

# Colour families for frames whose "inputs" is a list of dicts (1st set, 2nd set, ...)
SET_CMAPS = ["Blues", "Oranges", "Greens", "Purples", "Greys"]


def get_input_sets(frame):
    """Return the frame's inputs as a list of (set_label, {group: [files]}).

    "inputs" is either a single {group: [files]} dict (as before), or a list of
    such dicts, which are all drawn on the same canvas in different colour families.
    """
    inputs = frame["inputs"]
    if isinstance(inputs, dict):
        return [(None, inputs)]
    labels = frame.get("input_labels", [f"set{i}" for i in range(len(inputs))])
    return list(zip(labels, inputs))

# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def parse_value(value):
    """Turn the text value into an int/float/bool/None/list/dict where possible."""
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value  # plain string, e.g. lundtree, cuda, adamw


def flatten(prefix, value, out):
    """Flatten nested dicts/lists into out, joining keys with '_'.
    dict            -> prefix_key
    list of dicts   -> prefix_i_key       (each element)
                       prefix_key         (that key across all elements, as a list)
    anything else   -> stored as is
    """
    if isinstance(value, dict):
        for k, v in value.items():
            flatten(f"{prefix}_{k}", v, out)
    elif isinstance(value, (list, tuple)) and len(value) > 0 and all(isinstance(v, dict) for v in value):
        for i, v in enumerate(value):
            flatten(f"{prefix}_{i}", v, out)
        keys = []
        for v in value:
            keys += [k for k in v if k not in keys]
        for k in keys:
            flatten(f"{prefix}_{k}", [v.get(k) for v in value], out)
    else:
        out[prefix] = value


def import_results(filename):
    results = {"filename": filename}

    with open(filename) as file:
        for line in file:
            line = line.strip()
            if line == "" or line.startswith("#"):
                continue

            unpack = line.split(maxsplit=1)
            variable = unpack[0]
            value = parse_value(unpack[1]) if len(unpack) > 1 else None

            flatten(variable, value, results)

    return results

def as_numeric(value):
    """Return a float for scalars, a float array for lists, or None if not numeric."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, (list, tuple)):
        try:
            return np.asarray([np.nan if v is None else v for v in value], dtype=float)
        except (TypeError, ValueError):
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def shift_if_negative(arrays):
    """For losses that go negative: shift so the minimum is 1 (needed for log y)."""
    allvals = np.concatenate([np.atleast_1d(a) for a in arrays])
    delta = np.nanmin(allvals)
    if delta < 0:
        return [a - delta + 1 for a in arrays]
    return arrays

def ratio_to_min(array):
    """Divide out the minimum"""
    return array/np.min(array)

def fmt(v):
    return f"{v:.3g}" if isinstance(v, (int, float)) else str(v)


def make_plot(frame, y_metric, results, outdir, output_file, verbose=False):
    x_metric = frame["x"]

    input_sets = get_input_sets(frame)
    multi_set = len(input_sets) > 1

    # Collect (x, y) per group. Keys are (set index, group) so the same group name
    # (e.g. "Embed=64") can appear in several sets.
    data = {}
    for si, (_, inputs) in enumerate(input_sets):
        for group in inputs:
            data[(si, group)] = []
    for (si, group) in data:
        for in_file in input_sets[si][1][group]:
            if in_file not in results:
                continue
            res = results[in_file]
            if y_metric not in res:
                print(f"WARNING: '{y_metric}' not found in {in_file}, skipping")
                continue
            yval = as_numeric(res[y_metric])
            xval = as_numeric(res.get(x_metric))
            if yval is None:
                print(f"WARNING: '{y_metric}' in {in_file} is not numeric ({res[y_metric]!r}), skipping")
                continue
            data[(si, group)].append((xval, yval, in_file))

    if not any(data.values()):
        print(f"WARNING: nothing to plot for {frame['name']} / {y_metric}")
        return

    list_mode = any(np.ndim(y) > 0 for pts in data.values() for _, y, _ in pts)

    #For loss plots
    if "loss" in y_metric and frame.get("loss_treatment","raw")=="scale":
        for group, pts in data.items():
            if not pts:
                continue
            ys=[y for _, y, _ in pts]
            #ys = shift_if_negative([y for _, y, _ in pts])
            ys = shift_if_negative(ys)
            ys = ratio_to_min(ys)
            data[group] = [(x, y, f) for (x, _, f), y in zip(pts, ys)]

    fig, (ax,), _ = make_pads(1)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][1:] #black is for the target

    # Colour per (set, group): default colour cycle for a single set (as before),
    # light-to-dark shades of one colour map per set when there are several.
    group_colors = {}
    for si, (_, inputs) in enumerate(input_sets):
        groups = list(inputs)
        if multi_set:
            cmap = plt.get_cmap(SET_CMAPS[si % len(SET_CMAPS)])
            shades = np.linspace(0.4, 0.95, len(groups)) if len(groups) > 1 else [0.75]
            for group, shade in zip(groups, shades):
                group_colors[(si, group)] = cmap(shade)
        else:
            for gi, group in enumerate(groups):
                group_colors[(si, group)] = colors[gi % len(colors)]

    for (si, group), pts in data.items():
        if not pts:
            continue
        color = group_colors[(si, group)]
        set_label = input_sets[si][0]
        group_label = f"{set_label} {group}" if multi_set else group
        linestyle = LINESTYLES[(si if multi_set else list(input_sets[si][1]).index(group)) % len(LINESTYLES)]

        if not list_mode:
            # Scaling plot: one point per file, one line per group
            pts = [p for p in pts if p[0] is not None and np.ndim(p[0]) == 0]
            pts.sort(key=lambda p: p[0])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if verbose:
                print(group_label, xs, ys)
            ax.plot(xs, ys, marker="o", color=color, linestyle=linestyle, label=group_label)

        else:
            # List plot: one curve per file, shaded by the file's x value
            pts.sort(key=lambda p: (np.inf if p[0] is None or np.ndim(p[0]) > 0 else p[0]))
            alphas = np.linspace(0.35, 1.0, len(pts)) if len(pts) > 1 else [1.0]
            for (xval, yval, in_file), alpha in zip(pts, alphas):
                yval = np.atleast_1d(yval)
                if xval is not None and np.ndim(xval) > 0 and len(xval) == len(yval):
                    xs = xval
                    label = group_label if len(pts) == 1 else f"{group_label} ({os.path.basename(os.path.dirname(in_file))})"
                else:
                    xs = np.arange(len(yval))
                    label = f"{group_label} ({x_metric}={fmt(xval)})"
                if verbose:
                    print(label, list(xs), list(yval))
                ax.plot(xs, yval, marker="o", markersize=3, color=color, linestyle=linestyle, alpha=alpha, label=label)

    # Style
    scaled = "loss" in y_metric and frame.get("loss_treatment","raw")=="scale"
    ax.set_xlabel(frame.get("xlabel", get_label(x_metric)))
    ax.set_ylabel(frame.get("ylabel", get_label(y_metric) + (" / minimum" if scaled else "")))
    ax.set_xscale(frame.get("xscale", "log"))
    ax.set_yscale(frame.get("yscale", "log"))

    # Save output
    save_fig(fig, outdir, f"{output_file}_{frame['name']}_{y_metric}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Plot metrics from results files")
    parser.add_argument("-o", "--output-file", default="scaling", help="Output file prefix")
    parser.add_argument("-d", "--output-dir", default="./PlotsScaling/", help="Output directory")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print plotted values")
    args = parser.parse_args()

    # Load the results once, in case of overlap between frames
    allinputs = []
    for frame in frames:
        for _, inputs in get_input_sets(frame):
            for in_file in (f for files in inputs.values() for f in files):
                if os.path.isfile(in_file) and in_file not in allinputs:
                    allinputs.append(in_file)
    results = {filename: import_results(filename) for filename in allinputs}

    for frame in frames:
        ys = frame["y"] if isinstance(frame["y"], (list, tuple)) else [frame["y"]]
        for y_metric in ys:
            make_plot(frame, y_metric, results, args.output_dir, args.output_file, args.verbose)
