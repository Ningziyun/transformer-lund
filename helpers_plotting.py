import os,sys
import json
import time
import inspect
#os.environ.setdefault("MPLCONFIGDIR", os.path.join("/tmp", f"matplotlib-{os.environ.get('USER', 'user')}"))
#os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import numpy as np
import awkward as ak
import math
import argparse
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker

import fastjet

import torch

import helpers
import helpers_lundtree
import helpers_classifier
from helpers_style import LINESTYLES, get_label, make_pads, save_fig

# ---------------------------------------------------------------------
# Support functions
# ---------------------------------------------------------------------
def _resolve_hist2d_shape(nplots, hist2d_shape=None):
  if hist2d_shape is not None:
    nrows, ncols = hist2d_shape
    if nrows < 1 or ncols < 1:
      raise ValueError("--hist2d-shape values must be positive")
    if nrows * ncols < nplots:
      raise ValueError(
          f"--hist2d-shape {nrows} {ncols} has only {nrows * ncols} slots for {nplots} plots"
      )
    return nrows, ncols

  if nplots <= 3:
    return 1, nplots
  if nplots == 4:
    return 2, 2

  ncols = math.ceil(math.sqrt(nplots))
  nrows = math.ceil(nplots / ncols)
  return nrows, ncols

def _default_hist1d_ranges(inputs, display_order, quantiles=(0.5, 99.5), margin_fraction=0.05):
    ranges = []
    reference = inputs[0]
    for ii in range(reference.shape[1]):
        feature_idx = display_order[ii] if ii < len(display_order) else ii
        values = reference[:, feature_idx]
        values = values[np.isfinite(values)]
        if values.size == 0:
            ranges.append([-1.0, 1.0])
            continue

        vmin, vmax = np.percentile(values, quantiles)
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin = np.min(values)
            vmax = np.max(values)

        margin = margin_fraction * (vmax - vmin)
        if margin == 0:
            margin = 1.0
        ranges.append([vmin - margin, vmax + margin])
    return ranges

def _symmetric_limit(values, fallback=1.0):
    finite = []
    for value in values:
        arr = np.asarray(value)
        arr = arr[np.isfinite(arr)]
        if arr.size > 0:
            finite.append(np.abs(arr))
    if not finite:
        return fallback
    merged = np.concatenate(finite)
    if merged.size == 0:
        return fallback
    vmax = np.percentile(merged, 99.0)
    vmax = max(vmax, np.max(merged) if vmax == 0 else vmax)
    return vmax if vmax > 0 else fallback

def _representative_jets(graphs, Nexamples=4, seed=0):
    '''
    Indices of Nexamples representative jets for the graph plots, the same in every sample (the same conditioning jet for
    conditional models): drawn with a fixed seed among the original jets with a typical (inter-quartile) number of splits.
    '''
    n_nodes = np.array([len(g["parent"]) for g in graphs[0]])
    lo, hi = np.percentile(n_nodes, [25, 75])
    candidates = np.flatnonzero((n_nodes >= max(lo, 1)) & (n_nodes <= hi))
    if len(candidates)==0: candidates=np.arange(len(n_nodes))
    return np.sort(np.random.default_rng(seed).choice(candidates, min(Nexamples, len(candidates)), replace=False))

def _tree_layout(parent, iterations=300, repulsion=0.3):
    '''
    2D drawing positions of the nodes of a tree (preorder, parent index per node, -1 for the root). Starts from a radial
    layout (each subtree in an angular wedge proportional to its size, the depth as radius), then relaxes it with a short
    spring embedding (edges of unit length, all nodes repel), as in force-directed graph drawing. Deterministic.
    '''
    n = len(parent)
    if n == 0: return np.zeros((0, 2))

    #Radial start, children come after their parent in preorder so subtree sizes accumulate backwards
    size = np.ones(n)
    for node in range(n-1, 0, -1): size[parent[node]] += size[node]
    start, wedge, depth = np.zeros(n), np.zeros(n), np.zeros(n)
    wedge[0] = 2*np.pi
    offset = start.copy()
    for node in range(1, n):
        p = parent[node]
        wedge[node] = wedge[p] * size[node] / (size[p] - 1)
        start[node] = start[p] + offset[p]
        offset[p] += wedge[node]
        depth[node] = depth[p] + 1
    angle = start + wedge/2
    pos = np.stack([depth*np.cos(angle), depth*np.sin(angle)], axis=-1)

    #Spring relaxation with a cooling step size
    edges = np.array([(p, c) for c, p in enumerate(parent) if p >= 0], dtype=int).reshape(-1, 2)
    for it in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=-1) + np.eye(n)
        force = repulsion * (delta / dist[..., None]**3).sum(axis=1)
        d = pos[edges[:, 1]] - pos[edges[:, 0]]
        length = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9
        spring = (length - 1.0) * d / length
        np.add.at(force, edges[:, 0], spring)
        np.add.at(force, edges[:, 1], -spring)
        step = np.linalg.norm(force, axis=-1, keepdims=True) + 1e-9
        pos += force / step * np.minimum(step, 0.2 * (1 - it/iterations))
    return pos

def hist_metrics(counts_ref, counts_comp, sumw2_ref=None, sumw2_comp=None, normalize=True):
    '''
    Compatibility metrics of a comparison histogram to a reference histogram with the same binning.
    chi2 is the weighted-weighted two-histogram test (Gagunashvili, ROOT TH1::Chi2Test "WW"), with the per-bin variance given by the sum of squared weights (sumw2, defaults to the counts for unweighted histograms).
    With normalize the shapes are compared (ndof = Nbins used - 1), otherwise the absolute contents (ndof = Nbins used).
    Bins with zero variance in both histograms are skipped.
    JSD (Jensen-Shannon divergence, log base 2), hellinger and TV (total variation) compare the normalized histograms, all in [0,1].
    '''
    w1 = np.asarray(counts_ref, dtype=float).ravel()
    w2 = np.asarray(counts_comp, dtype=float).ravel()
    s1 = w1 if sumw2_ref is None else np.asarray(sumw2_ref, dtype=float).ravel()
    s2 = w2 if sumw2_comp is None else np.asarray(sumw2_comp, dtype=float).ravel()
    W1, W2 = w1.sum(), w2.sum()
    metrics = {"chi2": np.nan, "ndof": 0, "chi2_dof": np.nan, "JSD": np.nan, "hellinger": np.nan, "TV": np.nan}
    if W1 <= 0 or W2 <= 0:
        return metrics

    #Weighted chi2, (W2*w1 - W1*w2)^2 / (W2^2*s1 + W1^2*s2) written per normalized bin
    if normalize:
        num = (w1/W1 - w2/W2)**2
        var = s1/W1**2 + s2/W2**2
    else:
        num = (w1 - w2)**2
        var = s1 + s2
    used = var > 0
    ndof = int(used.sum()) - (1 if normalize else 0)
    chi2 = float(np.sum(num[used] / var[used]))

    #Distances between the normalized histograms, empty bins are safe here
    p, q = w1/W1, w2/W2
    m = 0.5*(p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_pm = np.sum(np.where(p > 0, p*np.log2(p/m), 0.0))
        kl_qm = np.sum(np.where(q > 0, q*np.log2(q/m), 0.0))

    metrics["chi2"] = chi2
    metrics["ndof"] = ndof
    metrics["chi2_dof"] = chi2/ndof if ndof > 0 else np.nan
    metrics["JSD"] = float(0.5*(kl_pm + kl_qm))
    metrics["hellinger"] = float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(p*q)))))
    metrics["TV"] = float(0.5*np.sum(np.abs(p - q)))
    return metrics

def store_hist_metrics(results, prefix, metrics, label=""):
    '''Store the hist_metrics of one comparison as results[prefix_chi2_dof], results[prefix_JSD], etc. and print them'''
    print(label, prefix, " ".join(f"{key} {value:.4g}" for key, value in metrics.items()))
    if results is None: return
    for key in ["chi2_dof", "JSD", "hellinger", "TV", "frac_outside"]:
        if key in metrics: results[f"{prefix}_{key}"] = metrics[key]

def fix_badjets(args, plot_inputs, results=None):
    #Check for bad values:
    for ii, jets in enumerate(plot_inputs[1:]):

        #Mask clearly nan-like jet
        mask_badconst= ~np.all(np.isfinite(jets), axis=-1) | (np.max(np.abs(jets), axis=-1) > 2e3)

        #Other weird jets
        if args.input_format=="4vec":
            eps=1e-12
            mask=jets[..., 0] > -1
            E  = np.where(mask, jets[..., 0], 0.0)
            px = np.where(mask, jets[..., 1], 0.0)
            py = np.where(mask, jets[..., 2], 0.0)
            pz = np.where(mask, jets[..., 3], 0.0)
            const_pt = np.sqrt(px**2 + py**2)
            const_eta = np.arcsinh(pz / np.maximum(const_pt, eps))
            const_phi = np.arctan2(py, px)

            jet_E  = E.sum(axis=1)
            jet_px = px.sum(axis=1)
            jet_py = py.sum(axis=1)
            jet_pz = pz.sum(axis=1)
            jet_pt = np.sqrt(jet_px**2 + jet_py**2)
            jet_eta = np.arcsinh(jet_pz / np.maximum(jet_pt, eps))
            jet_phi = np.arctan2(jet_py, jet_px)

            # Delta R(constituent, jet)
            deta = const_eta - jet_eta[:, None]
            deta[~mask]=0
            dphi = const_phi - jet_phi[:, None]
            dphi = np.arctan2( np.sin(dphi), np.cos(dphi)) # Wrap Delta phi into (-pi, pi], remove padded_const
            dphi[~mask]=0
            constituent_dR = np.sqrt(deta**2 + dphi**2)
            mask_badconst = mask_badconst | (constituent_dR > 0.8)

        #Other weird jets
        if args.input_format=="relvec":
            mask_badconst = mask_badconst | (jets[:,:,0]>1) | (jets[:,:,0] <-1)

        #Count them
        N_badconst = np.sum(mask_badconst)
        bad_jets = np.any(mask_badconst, axis=1)
        N_badjets = np.sum(bad_jets)
        if results: results[ii]["frac_bad"]=N_badconst/(jets.shape[0]*jets.shape[1]*jets.shape[2])
        print("frac_badconst %0.3e % 0.3e"%(N_badconst/(jets.shape[0]*jets.shape[1]*jets.shape[2]),N_badjets/(jets.shape[0]*jets.shape[1])))

        #mask if wanr
        if args.mask_bad:
            jets[mask_badconst] = -1

def hist_with_ratio(ax, rax, data_list, labels, linestyles, bin_range, xlabel, bins=20, ratio_ylim=(0.0, 2.0), weights=None, sumw2_ref=None, ylabel="counts"):
    '''
    Histograms of data_list on ax, and their ratio to data_list[0] on rax (placed underneath).
    The grey band on the ratio panel is the uncertainty of the reference: Poisson, or sqrt(sumw2_ref) for weighted histograms.
    bins is a number of equal bins over bin_range, or an array of bin edges. weights is an optional list of per-entry weights
    for each dataset (e.g. pre-filled histograms passed as bin centres weighted by their contents). xlabel and ylabel are names in LABELS.
    '''
    edges = np.asarray(bins, dtype=float) if np.ndim(bins) else np.linspace(bin_range[0], bin_range[1], bins + 1)
    if weights is not None and sumw2_ref is None: sumw2_ref = np.histogram(data_list[0], bins=edges, weights=weights[0]**2)[0]

    #Make main histogram
    counts = [ax.hist(d, bins=edges, weights=None if weights is None else weights[jj], histtype="step", color=f"C{jj}", linestyle=linestyles[jj % len(linestyles)], label=labels[jj])[0] for jj, d in enumerate(data_list)]
    ax.stairs(counts[0], edges, fill=True, color="C0", alpha=0.1, lw=0)

    #Make the ratio pannel
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = counts[0]
        rel_err = np.sqrt(ref if sumw2_ref is None else sumw2_ref) / ref
        rax.stairs(1 + rel_err, edges, baseline=1 - rel_err, fill=True, color="grey", alpha=0.3, lw=0)
        for jj, n in enumerate(counts[1:], 1): rax.stairs(n / ref, edges, baseline=None, color=f"C{jj}", linestyle=linestyles[jj % len(linestyles)])

    #Plot style
    ax.set_ylabel(get_label(ylabel))
    filled = np.concatenate(counts)[np.concatenate(counts) > 0]
    if len(filled)>0 and filled.max() < 10*filled.min(): ax.set_ylim(bottom=0) #less than a decade, nothing to see on a log axis
    else: ax.set_yscale("log")
    ax.tick_params(labelbottom=False)

    rax.axhline(1.0, color="grey", lw=0.8)
    rax.set_ylim(*ratio_ylim)
    rax.set_ylabel(get_label("ratio"))
    rax.set_xlabel(get_label(xlabel))
    rax.set_xlim(edges[0], edges[-1])
    rax.yaxis.set_major_locator(ticker.MaxNLocator(4, prune="both"))

    return counts, edges

# ---------------------------------------------------------------------
# Loss learning rate plots
# ---------------------------------------------------------------------
def loss_plot(loss_train,loss_test,out_dir="./Plots/",labels=None):
  '''Train and test loss of one run, or of several runs given as lists with their labels'''
  if labels is None: loss_train, loss_test = [loss_train], [loss_test]

  runs = []
  for train_arr, test_arr in zip(loss_train, loss_test):
    train_arr = np.asarray(train_arr, dtype=float)
    test_arr = np.asarray(test_arr, dtype=float)
    n_epochs = min(len(train_arr), len(test_arr))
    finite = np.isfinite(train_arr[:n_epochs]) & np.isfinite(test_arr[:n_epochs])
    if np.any(~finite):
      n_epochs = int(np.argmax(~finite))
      print(f"Loss history truncated at epoch {n_epochs}, next epoch contains nan/inf", flush=True)
    runs.append((train_arr[:n_epochs], test_arr[:n_epochs]))

  #Move to delta-loss if negative values
  min_total = min([np.min(arr) for run in runs for arr in run if len(arr)>0], default=0)
  shift = min_total-1 if min_total<0 else 0

  fig, (ax,), _ = make_pads(1)
  for jj, (train_arr, test_arr) in enumerate(runs):
    epochs = range(1, len(train_arr) + 1)
    ax.plot(epochs, train_arr-shift, marker="o", color=f"C{jj+1}", label="Train" if labels is None else labels[jj])
    ax.plot(epochs, test_arr-shift, marker="o", color=f"C{jj+1}", linestyle="--", label="Test" if labels is None else None)
  if labels is not None:
    for label, linestyle in (("Train", "-"), ("Test", "--")): ax.plot([], [], color="grey", linestyle=linestyle, label=label)
  ax.set_xlabel(get_label("epoch"))
  ax.set_ylabel(get_label("delta_loss" if shift else "loss"))
  ax.set_yscale("log")
  ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
  save_fig(fig, out_dir, "loss_vs_epoch")

def lr_plot(lr_history, out_dir="", labels=None):
    '''Learning rate of one run, or of several runs given as a list with their labels'''
    if lr_history is None or len(lr_history) == 0:
        return
    fig, (ax,), _ = make_pads(1)
    for jj, history in enumerate([lr_history] if labels is None else lr_history):
        ax.plot(range(1, len(history) + 1), history, marker="o", color=f"C{jj+1}", linestyle=LINESTYLES[jj % len(LINESTYLES)], label=None if labels is None else labels[jj])
    ax.set_xlabel(get_label("epoch"))
    ax.set_ylabel(get_label("lr"))
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    save_fig(fig, out_dir, "lr_vs_epoch")

# ---------------------------------------------------------------------
# Main plots
# ---------------------------------------------------------------------
# names in LABELS of each feature in the flat inputs, per input format
PROJECTION_LABELS = {
    "ktdr": ["log_kt", "log_inv_delta_R"],
    "4vec": ["E", "px", "py", "pz"],
    "relvec": ["ptfrac", "deta", "dphi"],
}

def projection_plot(args, inputs,labels=["original","generated","predicted"],out_dir="./Plots/", name="projection", unavailable_notes=None, feature_labels=None, results=None, xlabel_suffix=""):

    #Make ouput directory if needed
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    #Get ranges
    Ndim=inputs[0].shape[1]
    Nin=len(inputs)
    mins=np.full(Ndim, np.inf)
    maxs=np.full(Ndim, -np.inf)
    for ii in range(Ndim):
        for jj in range(Nin):
            mins[ii]=min(mins[ii],np.min(inputs[jj][:,ii]))
            maxs[ii]=max(maxs[ii],np.max(inputs[jj][:,ii]))

    #make plot, one pad per feature
    features=[feature_labels[ii] if feature_labels is not None and ii < len(feature_labels) else f"feature {ii}" for ii in range(Ndim)]
    fig, axs, raxs = make_pads(Ndim, ratio=True)
    metrics=[[] for _ in inputs[1:]]
    for ii in range(Ndim):
        xlabel = get_label(features[ii]) if not xlabel_suffix else get_label(features[ii]).replace(" [GeV]","")+xlabel_suffix #no units after the preprocessing
        counts, _ = hist_with_ratio(axs[ii], raxs[ii], [p[:,ii] for p in inputs], labels, LINESTYLES, (mins[ii], maxs[ii]), xlabel)
        for jj, m in enumerate(metrics): m.append(hist_metrics(counts[0], counts[jj+1]))

    #Add some notes if needed
    if unavailable_notes:
        note_text = "Unavailable: " + ", ".join(f"{label} ({reason})" for label, reason in unavailable_notes)
        fig.text(0.01, 0.99, note_text, ha="left", va="top", fontsize=8)

    #Save the metrics of each marginal, list over features of dicts {chi2_dof, JSD, hellinger, TV, ...}
    for jj, ms in enumerate(metrics):
        for feature, m in zip(features, ms): print(f"{labels[jj+1]} {name} {feature}", " ".join(f"{key} {value:.4g}" for key, value in m.items()))
        if results is not None: results[jj][name+"_metrics"]=ms

    #Classifier two-sample test on the full Ndim rows, if requested
    if args is not None and getattr(args, "c2st", False) and Nin>1: helpers_classifier.c2st(inputs, args, results, labels=labels, out_dir=out_dir, name=name)

    save_fig(fig, out_dir, name, panels=features)

def lundtree_projection_plot(args, inputs, labels=["original","generated","predicted"], out_dir="./Plots/", name="projection", unavailable_notes=None, results=None):
    """
    Projections of flat physical lund-tree tokens [Ntokens, Nfeat+1]. Each feature is histogrammed over splitting nodes only
    (leaves and padding carry placeholder values), and a separate panel compares the fraction of split, leaf and padding tokens.
    """
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    features=helpers_lundtree.SPLIT_FEATURE_NAMES
    splits=[p[p[:,-1]==1] for p in inputs]
    fig, axs, raxs = make_pads(len(features)+1, ratio=True)

    #Feature shapes of the splitting nodes, normalized per split (the node-type panel compares the number of splits)
    for ii, feature in enumerate(features):
        circular = ii == helpers_lundtree.VARPHI
        lo,hi = (-np.pi,np.pi) if circular else (min(np.min(p[:,ii]) for p in splits), max(np.max(p[:,ii]) for p in splits))
        hist_with_ratio(axs[ii], raxs[ii], [p[:,ii] for p in splits], labels, LINESTYLES, (lo,hi), feature, bins=40, weights=[np.full(len(p),40/(hi-lo)/len(p)) for p in splits], ylabel="density")
        if circular:
            axs[ii].set_yscale("linear") #nearly flat, a log axis would exaggerate few-percent differences
            axs[ii].set_ylim(bottom=0)

    #Node-type proportions over all tokens
    hist_with_ratio(axs[-1], raxs[-1], [p[:,-1] for p in inputs], labels, LINESTYLES, None, "split", bins=[-1.5,-0.5,0.5,1.5], weights=[np.full(len(p),1/len(p)) for p in inputs], ylabel="fraction")
    raxs[-1].set_xticks([-1,0,1],["padding","leaf","split"])
    axs[-1].set_yscale("linear")
    axs[-1].set_ylim(bottom=0)

    if unavailable_notes:
        note_text = "Unavailable: " + ", ".join(f"{label} ({reason})" for label, reason in unavailable_notes)
        fig.text(0.01, 0.99, note_text, ha="left", va="top", fontsize=8)

    #Classifier two-sample test on the full token rows (features and split flag), if requested
    if args is not None and getattr(args, "c2st", False) and len(inputs)>1: helpers_classifier.c2st(inputs, args, results, labels=labels, out_dir=out_dir, name=name)

    save_fig(fig, out_dir, name, panels=[*features, "node_type"])

def lund_plot(
    inputs,
    Njet=None,
    labels=["original","generated","predicted"],
    out_dir="./Plots/",
    hist2d_xrange=None,
    hist2d_yrange=None,
    hist2d_bins=(20, 20),
    hist2d_shape=None,
    hist2d_layout=None,
    unavailable_notes=None,
    name="lund",
    title="Lund plane",
):
    #Sanity check input size
    Nin=len(inputs)
    Ndim=inputs[0].shape[1]
    if Ndim!=2:
        raise ValueError("Gave more then 2D inputs to lund-plot")

    #Get some plotting stuff
    unavailable_notes = unavailable_notes or []
    Nplots = Nin + len(unavailable_notes)

    #Get ranges
    mins=np.zeros(Ndim)
    maxs=np.zeros(Ndim)
    for ii in range(Ndim):
        for jj in range(Nin):
            mins[ii]=min(mins[ii],np.min(inputs[jj][:,ii]))
            maxs[ii]=max(maxs[ii],np.max(inputs[jj][:,ii]))
    x_range = hist2d_xrange if hist2d_xrange is not None else [mins[1], maxs[1]]
    y_range = hist2d_yrange if hist2d_yrange is not None else [mins[0], maxs[0]]

    # Create subplots for each input (original, generated, etc.)
    if hist2d_shape is None:
        hist2d_shape = hist2d_layout
    nrows, ncols = _resolve_hist2d_shape(Nplots, hist2d_shape)
    fig, axs, caxs = make_pads(Nplots, ncols, cbar=1)

    #make plot
    hists = []
    for jj in range(Nin):
        ax = axs[jj]

        # Plot 2D histogram
        hists.append(ax.hist2d(inputs[jj][:, 1], inputs[jj][:, 0], range=[x_range, y_range], bins=hist2d_bins, cmap="viridis", norm="log", edgecolor="face", weights=np.full((len(inputs[jj][:, 0])), 1/Njet)))

        # Add titles and labels
        ax.set_title(title)
        ax.text(0.96, 0.95, labels[jj], ha="right", va="top", transform=ax.transAxes)

        # Axis labels
        ax.set_xlabel(get_label("log_inv_delta_R"))
        ax.set_ylabel(get_label("log_kt"))

    # Add colorbars, with the same scale for every hist
    filled = np.concatenate([h[0][h[0] > 0] for h in hists])
    for h, (cax,) in zip(hists, caxs):
        h[3].set_clim(filled.min(), max(filled.max(), 10*filled.min()))
        fig.colorbar(h[3], cax=cax, label=get_label("lund_density"))
        cax.yaxis.set_minor_formatter(ticker.NullFormatter())

    #If instead of plot filling in with a text saying not available
    for offset, (label, reason) in enumerate(unavailable_notes):
        ax = axs[Nin + offset]
        ax.set_title(label)
        ax.text(0.5, 0.5, f"Plot unavailable\n{reason}", ha="center", va="center", transform=ax.transAxes, fontsize=8, wrap=True,)
        ax.set_xticks([])
        ax.set_yticks([])
        caxs[Nin + offset][0].set_visible(False)

    # Save
    save_fig(fig, out_dir, name, panels=labels[:Nin])

def lund_plot_ratio(
    inputs,
    results=None,
    Njet=None,
    labels=["original","generated","predicted"],
    out_dir="./Plots/",
    hist2d_xrange=None,
    hist2d_yrange=None,
    hist2d_bins=(20, 20),
    hist2d_shape=None,
    hist2d_layout=None,
    unavailable_notes=None,
    min_reference_count=5,
    max_abs_diff=1.0,
    name="lund_ratio",
    title="Lund plane",
):

    '''
    Fractional difference (original - generated) / original = 1 - generated / original of the Lund plane, in the bins with at least
    min_reference_count original entries: the support of the original, outlined in black. The color is clipped at +/- max_abs_diff.
    Outside of it the fraction is meaningless, so the second color scale shows the generated splits per jet that land there.
    The stored metrics use every entry, also the ones outside of the plotted range, and frac_outside is the fraction of the
    generated entries outside of the support.
    '''

    #Sanity check input size
    Nin=len(inputs)
    Ndim=inputs[0].shape[1]
    if Ndim!=2:
        raise ValueError("Gave more then 2D inputs to lund-plot")
    if Nin<=1:
        raise ValueError("Gave only 1 hists to lund-plot")

    #Get some plotting stuff
    unavailable_notes = unavailable_notes or []
    Nplots = Nin-1 + len(unavailable_notes)

    #Get ranges
    mins=np.zeros(Ndim)
    maxs=np.zeros(Ndim)
    for ii in range(Ndim):
        for jj in range(Nin):
            mins[ii]=min(mins[ii],np.min(inputs[jj][:,ii]))
            maxs[ii]=max(maxs[ii],np.max(inputs[jj][:,ii]))
    x_range = hist2d_xrange if hist2d_xrange is not None else [mins[1], maxs[1]]
    y_range = hist2d_yrange if hist2d_yrange is not None else [mins[0], maxs[0]]

    # Create subplots for each input (original, generated, etc.)
    if hist2d_shape is None:
        hist2d_shape = hist2d_layout
    nrows, ncols = _resolve_hist2d_shape(Nplots, hist2d_shape)
    fig, axs, caxs = make_pads(Nplots, ncols, cbar=2)

    #make the hists, the first and last bins catch everything outside of the plotted range
    x_edges, y_edges = [np.linspace(*r, b + 1) for r, b in zip((x_range, y_range), hist2d_bins)]
    flow_edges = [np.concatenate([[-np.inf], edges, [np.inf]]) for edges in (x_edges, y_edges)]
    counts = [np.histogram2d(arr[:, 1], arr[:, 0], bins=flow_edges)[0] for arr in inputs]
    support = counts[0] >= max(1, int(min_reference_count))
    plotted = support[1:-1, 1:-1]

    #Now make the ratio hist inside the support, and the density of the generated entries outside of it
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_maps = [np.where(support, (counts[0] - c) / counts[0], np.nan)[1:-1, 1:-1] for c in counts[1:]]
    outside_maps = [np.where(~support & (c > 0), c / Njet, np.nan)[1:-1, 1:-1] for c in counts[1:]]

    #Add some maxes to the changes
    vmax = _symmetric_limit(ratio_maps, fallback=1.0)
    if max_abs_diff is not None and max_abs_diff > 0:
        vmax = min(vmax, float(max_abs_diff))
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    outside_norm = mcolors.LogNorm(1/Njet, max([10/Njet] + [np.nanmax(m) for m in outside_maps if np.any(m > 0)])) #from a single entry, at least a decade
    outside_cmap = mcolors.ListedColormap(plt.get_cmap("Greys")(np.linspace(0.4, 1.0, 256))) #not a hue of the other scale, also for the colour-blind

    #Outline of the support, the bin edges where it changes
    padded = np.pad(plotted, 1)
    xv, yv = np.nonzero(padded[1:, 1:-1] != padded[:-1, 1:-1])
    xh, yh = np.nonzero(padded[1:-1, 1:] != padded[1:-1, :-1])

    #make plot
    for jj, (ratio_map, outside_map) in enumerate(zip(ratio_maps, outside_maps)):
        ax = axs[jj]
        extent = [x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]]
        image = ax.imshow(ratio_map.T, origin="lower", extent=extent, aspect="auto", cmap="coolwarm", norm=norm,)
        outside_image = ax.imshow(outside_map.T, origin="lower", extent=extent, aspect="auto", cmap=outside_cmap, norm=outside_norm,)
        ax.vlines(x_edges[xv], y_edges[yv], y_edges[yv + 1], color="black", lw=0.8)
        ax.hlines(y_edges[yh], x_edges[xh], x_edges[xh + 1], color="black", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel(get_label("log_inv_delta_R"))
        ax.set_ylabel(get_label("log_kt"))

        #Save some metrics
        metrics = hist_metrics(counts[0], counts[jj+1]) #unweighted counts, sumw2 = counts
        metrics["frac_outside"] = counts[jj+1][~support].sum() / counts[jj+1].sum()
        mean_diff = (ratio_map[~np.isnan(ratio_map)]**2).mean()
        store_hist_metrics(None if results is None else results[jj], name, metrics, label=labels[jj+1])
        if results is not None: results[jj][f"{name}_mean_diff"]=mean_diff
        print("lund_mean_diff", mean_diff, "target frac_outside", counts[0][~support].sum() / counts[0].sum())
        ax.text(0.96, 0.95, labels[jj+1], ha="right", va="top", transform=ax.transAxes)
        ax.text(0.96, 0.87, f"{get_label('outside')}: {100*metrics['frac_outside']:.2g}%", ha="right", va="top", transform=ax.transAxes, fontsize="small", color=outside_cmap(0.8))

        # Add colorbars
        fig.colorbar(image, cax=caxs[jj][1], extend="min" if vmax==1 else "both", label=get_label("lund_ratio"))
        fig.colorbar(outside_image, cax=caxs[jj][0], label=get_label("lund_outside"))
        caxs[jj][0].yaxis.set_minor_formatter(ticker.NullFormatter())

    #If instead of plot filling in with a text saying not available
    for offset, (label, reason) in enumerate(unavailable_notes):
        ax = axs[Nin-1 + offset]
        ax.set_title(label)
        ax.text(0.5, 0.5, f"Plot unavailable\n{reason}", ha="center", va="center", transform=ax.transAxes, fontsize=8, wrap=True,)
        ax.set_xticks([])
        ax.set_yticks([])
        for cax in caxs[Nin-1 + offset]: cax.set_visible(False)

    #save
    save_fig(fig, out_dir, name, panels=labels[1:Nin])

def EEC_plot(plot_inputs, results=None, labels=["original","generated","predicted"], out_dir="./Plots/", chunk_size=1000,):
    '''
    EEC(R) = 1/pt(jet) sum pt_i pt_j delta(R - R_ij)
    Drawn twice: linear R bins (EEC) and logarithmic R bins (EEC_logx), the latter divided by each bin's width in R.
    '''
    binnings = {"EEC": np.linspace(0, 1.2, 101), "EEC_logx": np.geomspace(1e-4, 1.2, 101)}

    eps=1e-12
    EEC={name: [] for name in binnings}
    EEC_w2={name: [] for name in binnings}
    for ii,jets in enumerate(plot_inputs):
        #The pair arrays are [Njet, Nconst, Nconst], so accumulate the histograms over chunks of jets to bound memory
        hists={name: np.zeros(len(edges)-1) for name, edges in binnings.items()}
        hist_w2={name: np.zeros(len(edges)-1) for name, edges in binnings.items()} #sum of squared weights for the chi2 and ratio band
        triangle_mask = np.triu(np.ones((jets.shape[1], jets.shape[1]), dtype=bool),k=1)
        for start in range(0, len(jets), chunk_size):
            chunk = jets[start:start+chunk_size]

            # slice 4-vectors   dim=[Njet, Nconst], padded values set to zero for numerical safety
            const_mask = (chunk[..., 0] > -1) & np.all(np.isfinite(chunk), axis=-1) & (np.max(np.abs(chunk), axis=-1) < 1e6)
            px = np.where(const_mask, chunk[..., 1], 0.0)
            py = np.where(const_mask, chunk[..., 2], 0.0)
            pz = np.where(const_mask, chunk[..., 3], 0.0)

            pt = np.sqrt(px**2 + py**2)
            p = np.sqrt(px**2 + py**2 + pz**2)
            jet_pt = np.sqrt(px.sum(axis=1)**2 + py.sum(axis=1)**2) #dim=[Njet]
            eta = 0.5 * np.log((p + pz + eps)/(p - pz + eps)) # Protect against division by zero
            phi = np.arctan2(py, px)

            #Only the real pairs i<j are kept, so build them from the masked indices   dim=[Npairs]
            mask = const_mask[:, :, None] & const_mask[:, None, :] & triangle_mask[None, :, :]
            jet_idx, i_idx, j_idx = np.nonzero(mask)
            deta = eta[jet_idx, i_idx] - eta[jet_idx, j_idx]
            dphi = phi[jet_idx, i_idx] - phi[jet_idx, j_idx]
            dphi = np.arctan2(np.sin(dphi), np.cos(dphi)) # Wrap into (-pi, pi]
            DR = np.sqrt(deta**2 + dphi**2)
            e_weights = pt[jet_idx, i_idx] * pt[jet_idx, j_idx] / (jet_pt[jet_idx]**2 + eps)

            for name, edges in binnings.items():
                hists[name] += np.histogram(DR, bins=edges, weights=e_weights)[0]
                hist_w2[name] += np.histogram(DR, bins=edges, weights=e_weights**2)[0]

        hists["EEC_logx"] = hists["EEC_logx"] / np.diff(binnings["EEC_logx"])
        hist_w2["EEC_logx"] = hist_w2["EEC_logx"] / np.diff(binnings["EEC_logx"])**2
        for name in binnings:
            EEC[name].append(hists[name])
            EEC_w2[name].append(hist_w2[name])

    for jj in range(1, len(plot_inputs)):
        store_hist_metrics(None if results is None else results[jj-1], "EEC", hist_metrics(EEC["EEC"][0], EEC["EEC"][jj], EEC_w2["EEC"][0], EEC_w2["EEC"][jj]), label=labels[jj])

    #Plot the filled histograms with a ratio panel, as bin centres weighted by their contents
    for name, edges in binnings.items():
        fig, (ax,), (rax,) = make_pads(1, ratio=True)
        centres = [0.5*(edges[:-1] + edges[1:]) for _ in EEC[name]]
        hist_with_ratio(ax, rax, centres, labels, LINESTYLES, None, "R", bins=edges, weights=EEC[name], sumw2_ref=EEC_w2[name][0], ylabel="EEC")
        if name == "EEC_logx": ax.set_xscale("log")
        save_fig(fig, out_dir, name)

    return

def E3C_plot(plot_inputs, results=None, labels=["original","generated","predicted"], out_dir="./Plots/", max_triplets=2e7,):
    '''
    Projected 3-point energy correlator, same conventions as EEC_plot:
    E3C(R_L) = 1/pt(jet)^3 sum_{i<j<k} pt_i pt_j pt_k delta(R_L - max(R_ij, R_ik, R_jk))
    The triplets are [Njet, Nconst, Nconst, Nconst], so jets are processed in chunks of similar multiplicity,
    trimmed to the largest multiplicity in the chunk and holding about max_triplets entries.
    Drawn twice: linear R_L bins (E3C) and logarithmic R_L bins (E3C_logx), the latter divided by each bin's width in R_L.
    '''
    binnings = {"E3C": np.linspace(0, 1.2, 101), "E3C_logx": np.geomspace(1e-4, 1.2, 101)}

    eps=1e-12
    E3C={name: [] for name in binnings}
    E3C_w2={name: [] for name in binnings}
    for ii,jets in enumerate(plot_inputs):
        hists={name: np.zeros(len(edges)-1) for name, edges in binnings.items()}
        hist_w2={name: np.zeros(len(edges)-1) for name, edges in binnings.items()} #sum of squared weights for the chi2 and ratio band

        #Move the valid constituents to the front of each jet and order the jets by multiplicity
        valid = (jets[..., 0] > -1) & np.all(np.isfinite(jets), axis=-1) & (np.max(np.abs(jets), axis=-1) < 1e6)
        front = np.argsort(~valid, axis=1, kind="stable")
        jets = np.take_along_axis(jets, front[..., None], axis=1)
        multiplicity = valid.sum(axis=1)
        order = np.argsort(multiplicity)
        jets, multiplicity = jets[order], multiplicity[order]

        start = 0
        while start < len(jets):
            #Grow the chunk while it stays within the triplet budget at its largest multiplicity
            stop = start + 1
            while stop < len(jets) and (stop + 1 - start) * max(multiplicity[stop], 1)**3 <= max_triplets:
                stop += 1
            Nconst = max(int(multiplicity[stop-1]), 1)
            chunk = jets[start:stop, :Nconst]
            start = stop
            triangle_mask = np.zeros((Nconst, Nconst, Nconst), dtype=bool) #i<j<k
            ii_, jj_, kk_ = np.meshgrid(np.arange(Nconst), np.arange(Nconst), np.arange(Nconst), indexing="ij")
            triangle_mask[(ii_ < jj_) & (jj_ < kk_)] = True

            # slice 4-vectors   dim=[Njet, Nconst], padded values set to zero for numerical safety
            const_mask = (chunk[..., 0] > -1) & np.all(np.isfinite(chunk), axis=-1) & (np.max(np.abs(chunk), axis=-1) < 1e6)
            px = np.where(const_mask, chunk[..., 1], 0.0)
            py = np.where(const_mask, chunk[..., 2], 0.0)
            pz = np.where(const_mask, chunk[..., 3], 0.0)

            pt = np.sqrt(px**2 + py**2)
            p = np.sqrt(px**2 + py**2 + pz**2)
            jet_pt = np.sqrt(px.sum(axis=1)**2 + py.sum(axis=1)**2) #dim=[Njet]
            eta = 0.5 * np.log((p + pz + eps)/(p - pz + eps))
            phi = np.arctan2(py, px)

            #Get DR     dim=[Njet, Nconst, Nconst]
            deta = eta[:, :, None] - eta[:, None, :]
            dphi = np.arctan2(np.sin(phi[:, :, None] - phi[:, None, :]), np.cos(phi[:, :, None] - phi[:, None, :]))
            DR = np.sqrt(deta**2 + dphi**2)

            #Largest side of each triplet   dim=[Njet, Nconst, Nconst, Nconst]
            RL = np.maximum(np.maximum(DR[:, :, :, None], DR[:, :, None, :]), DR[:, None, :, :])
            weights = pt[:, :, None, None] * pt[:, None, :, None] * pt[:, None, None, :] / (jet_pt[:, None, None, None]**3 + eps)
            mask = const_mask[:, :, None, None] & const_mask[:, None, :, None] & const_mask[:, None, None, :] & triangle_mask[None]

            for name, edges in binnings.items():
                hists[name] += np.histogram(RL[mask], bins=edges, weights=weights[mask])[0]
                hist_w2[name] += np.histogram(RL[mask], bins=edges, weights=weights[mask]**2)[0]

        hists["E3C_logx"] /= np.diff(binnings["E3C_logx"])
        hist_w2["E3C_logx"] /= np.diff(binnings["E3C_logx"])**2
        for name in binnings:
            E3C[name].append(hists[name])
            E3C_w2[name].append(hist_w2[name])

    peaks = {name: max(float(np.max(h)) for h in hs) for name, hs in E3C.items()}
    for jj in range(1, len(plot_inputs)):
        store_hist_metrics(None if results is None else results[jj-1], "E3C", hist_metrics(E3C["E3C"][0], E3C["E3C"][jj], E3C_w2["E3C"][0], E3C_w2["E3C"][jj]), label=labels[jj])

    #Plot the filled histograms with a ratio panel, as bin centres weighted by their contents
    for name, edges in binnings.items():
        fig, (ax,), (rax,) = make_pads(1, ratio=True)
        centres = [0.5*(edges[:-1] + edges[1:]) for _ in E3C[name]]
        hist_with_ratio(ax, rax, centres, labels, LINESTYLES, None, "R_L", bins=edges, weights=E3C[name], sumw2_ref=E3C_w2[name][0], ylabel="E3C")
        if name == "E3C_logx": ax.set_xscale("log")
        #Bins holding only vanishingly small triplet weights would otherwise stretch the log axis by tens of decades
        if peaks[name] > 0: ax.set_ylim(bottom=peaks[name]*1e-6)
        save_fig(fig, out_dir, name)

    return

def highlevel_plot(plot_inputs, results=None, labels=["original","generated","predicted"], out_dir="./Plots/",):
    '''
    Plot with the consitient multiplicity, jet-pt, jet-mass, DR(const, j), and etc
    '''

    names = ["jet_pt", "jet_mass", "jet_eta", "const_dphi", "const_deta", "const_dR", "multiplicity", "tau21", "tau32", "d2", "msd", "log_m2_pt2"]
    Nplots=len(names)
    fig, axs_list, rax_list = make_pads(Nplots, ratio=True)

    eps = 1e-12
    plots=[ [] for _ in range(Nplots)]
    for ii,jets in enumerate(plot_inputs):
        # Valid mask, to set padded values to zerfor numerical safety
        mask = (jets[..., 0] > -1) & np.all(np.isfinite(jets), axis=-1) & (np.max(np.abs(jets), axis=-1) < 1e6)

        # Constituent four-vectors      dim=[Njet, Nconst]
        E  = np.where(mask, jets[..., 0], 0.0)
        px = np.where(mask, jets[..., 1], 0.0)
        py = np.where(mask, jets[..., 2], 0.0)
        pz = np.where(mask, jets[..., 3], 0.0)

        # Constituent multiplicity
        multiplicity = mask.sum(axis=1)

        # Jet 4-vector          dim=[Njet]
        jet_E  = E.sum(axis=1)
        jet_px = px.sum(axis=1)
        jet_py = py.sum(axis=1)
        jet_pz = pz.sum(axis=1)
        jet_pt = np.sqrt(jet_px**2 + jet_py**2)

        jet_mass_squared = (jet_E**2 - jet_px**2 - jet_py**2 - jet_pz**2)
        jet_mass = np.sqrt(np.maximum(jet_mass_squared, 0.0)) # Numerical precision can occasionally make m^2 slightly negative

        jet_p = np.sqrt(jet_px**2 + jet_py**2 + jet_pz**2)
        #jet_eta = 0.5 * np.log((jet_p + jet_pz + eps) / (jet_p - jet_pz + eps))
        jet_eta = np.arcsinh(jet_pz / np.maximum(jet_pt, eps))
        jet_phi = np.arctan2(jet_py, jet_px)

        # Constituent eta and phi
        const_pt = np.sqrt(px**2 + py**2)
        const_p = np.sqrt(px**2 + py**2 + pz**2)
        #const_eta = 0.5 * np.log((const_p + pz + eps) / (const_p - pz + eps))
        const_eta = np.arcsinh(pz / np.maximum(const_pt, eps))
        const_phi = np.arctan2(py, px)

        # Delta R(constituent, jet)
        deta = const_eta - jet_eta[:, None]
        deta[~mask]=0
        dphi = const_phi - jet_phi[:, None]
        dphi = np.arctan2( np.sin(dphi), np.cos(dphi)) # Wrap Delta phi into (-pi, pi], remove padded_const
        dphi[~mask]=0
        constituent_dR = np.sqrt(deta**2 + dphi**2)

        # Get substructure plpts
        good = multiplicity > 0  # fastjet needs at least one constituent
        const = ak.unflatten(ak.zip({"px": px[mask], "py": py[mask], "pz": pz[mask], "E": E[mask]}), multiplicity[good])
        cs = fastjet.ClusterSequence(const, fastjet.JetDefinition(fastjet.cambridge_algorithm, 10.0))
        tau = ak.to_numpy(cs.njettiness(njets=[1, 2, 3], beta=1.0, R0=0.8))  # tau_1, tau_2, tau_3 (one-pass kt axes)
        d2 = ak.to_numpy(cs.exclusive_jets_energy_correlator(njets=1, func="d2", beta=1.0))
        msd = ak.to_numpy(cs.exclusive_jets_softdrop_grooming(njets=1, beta=0, symmetry_cut=0.1, R0=0.8).msoftdrop)
        with np.errstate(divide="ignore", invalid="ignore"):
            tau21 = tau[:, 1] / tau[:, 0]
            tau32 = tau[:, 2] / tau[:, 1]
            log_mpt=np.log(jet_mass**2/jet_pt**2)
        log_mpt=np.nan_to_num(log_mpt,nan=1,posinf=1,neginf=1)

        plots[0].append(jet_pt)
        plots[1].append(jet_mass)
        plots[2].append(jet_eta)
        plots[3].append(dphi[mask])
        plots[4].append(deta[mask])
        plots[5].append(constituent_dR[mask])
        plots[6].append(multiplicity)
        plots[7].append(tau21[np.isfinite(tau21)])
        plots[8].append(tau32[np.isfinite(tau32)])
        plots[9].append(d2[np.isfinite(d2)])
        plots[10].append(msd[np.isfinite(msd)])
        plots[11].append(log_mpt)

    #Get ranges to use
    mins=np.full(Nplots, np.inf)
    maxs=np.full(Nplots, -np.inf)
    for ii in range(Nplots):
        for jj in range(len(plot_inputs)):
            mins[ii]=min(mins[ii],np.min(plots[ii][jj]))
            maxs[ii]=max(maxs[ii],np.max(plots[ii][jj]))

    #Plot stuff
    metrics = [{} for _ in plot_inputs[1:]]
    for ip, key in enumerate(names):
        #Integer multiplicity gets one bin per value, equal-width bins would alternately catch one and two values
        bins = np.arange(mins[ip]-0.5, maxs[ip]+1.5) if key=="multiplicity" else 20
        counts, _ = hist_with_ratio(axs_list[ip], rax_list[ip], plots[ip], labels, LINESTYLES, (mins[ip], maxs[ip]), key, bins=bins)
        for jj, m in enumerate(metrics): m[key] = hist_metrics(counts[0], counts[jj+1])

    #Save the metrics of each observable, dict over observables of dicts {chi2_dof, JSD, hellinger, TV, ...}
    for jj, ms in enumerate(metrics):
        for key, m in ms.items(): print(f"{labels[jj+1]} highlevel {key}", " ".join(f"{k} {v:.4g}" for k, v in m.items()))
        if results is not None: results[jj]["highlevel_metrics"]=ms

    save_fig(fig, out_dir, "highlevel", panels=names)

    return

def lund_graph_plot(graphs, labels=["original","generated","predicted"], out_dir="./Plots/", name="lund_graph", Nexamples=3, seed=0):
    '''
    Representative Lund graphs (see helpers_lundtree.lund_graph), one row per sample and one column per jet. The columns are the
    same jets in every sample (the same conditioning jet for conditional models), drawn among the original jets with a typical
    (inter-quartile) number of splits. Each split is a node at [log(1/DR), log(kt)] connected to its parent split, coloured by
    its depth in the tree. The primary plane is the outlined sub-chain joined by black edges, secondary splits have grey edges.
    Without the full tree (ktdr) only the primary chain is drawn. The panels share axes from the 0.5-99.5% range of the drawn
    splits (not the primary-plane hist2d ranges, the secondary splits reach far below them), so outliers can't squash them.
    '''
    Nin=len(graphs)
    full = graphs[0][0]["leaf_depth"] is not None
    examples = _representative_jets(graphs, Nexamples, seed)

    #Shared axis ranges and depth colour scale
    drawn = np.concatenate([gs[ii]["points"] for gs in graphs for ii in examples] + [np.zeros((0, 2))])
    drawn = drawn[np.all(np.isfinite(drawn), axis=-1)]
    lims = np.percentile(drawn, [0.5, 99.5], axis=0) if len(drawn) else np.array([[-1.0, -1.0], [1.0, 1.0]])
    margin = 0.05*(lims[1] - lims[0]) + 0.1
    lims[0, 0] -= 0.3*(lims[1, 0] - lims[0, 0]) #room for the legend below
    max_depth = max([int(gs[ii]["depth"].max()) for gs in graphs for ii in examples if len(gs[ii]["depth"])] + [1])
    norm = mcolors.Normalize(vmin=0, vmax=max_depth)
    cmap = plt.get_cmap("viridis")

    fig, axs, caxs = make_pads(Nin*len(examples), len(examples), cbar=1)
    panels = []
    for jj, gs in enumerate(graphs):
        for kk, index in enumerate(examples):
            ax, (cax,) = axs[jj*len(examples) + kk], caxs[jj*len(examples) + kk]
            g = gs[index]
            x, y = g["points"][:, 1], g["points"][:, 0]

            #Edges child -> parent split, the primary plane on top
            for child in np.flatnonzero(g["parent"] >= 0):
                parent = g["parent"][child]
                on_primary = g["primary"][child]
                ax.plot([x[parent], x[child]], [y[parent], y[child]], color="black" if on_primary else "grey", lw=1.5 if on_primary else 0.8, zorder=2 if on_primary else 1)

            #Nodes, primary outlined on top and the root (first declustering) as a star
            primary = g["primary"]
            ax.scatter(x[~primary], y[~primary], c=g["depth"][~primary], cmap=cmap, norm=norm, s=18, zorder=3)
            ax.scatter(x[primary], y[primary], c=g["depth"][primary], cmap=cmap, norm=norm, s=45, edgecolors="black", linewidths=1.0, zorder=4)
            if len(x): ax.scatter(x[:1], y[:1], marker="*", s=110, color="red", edgecolors="black", linewidths=0.5, zorder=5)

            ax.set_title(f"Jet {index}, {len(x)} splits")
            ax.text(0.96, 0.95, labels[jj], ha="right", va="top", transform=ax.transAxes)
            ax.set_xlabel(get_label("log_inv_delta_R"))
            ax.set_ylabel(get_label("log_kt"))
            ax.set_xlim(lims[0, 1] - margin[1], lims[1, 1] + margin[1])
            ax.set_ylim(lims[0, 0] - margin[0], lims[1, 0] + margin[0])

            #Legend and depth colour bar
            ax.plot([], [], marker="*", color="red", markeredgecolor="black", markeredgewidth=0.5, linestyle="", markersize=9, label=get_label("first_split"))
            ax.plot([], [], marker="o", color="grey", markeredgecolor="black", lw=1.5, markersize=6, label=get_label("primary"))
            if full: ax.plot([], [], marker="o", color="grey", lw=0.8, markersize=4, label=get_label("secondary"))
            fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, label=get_label("depth" if full else "depth_primary"))
            cax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
            panels.append(f"{labels[jj]}_jet{index}")

    save_fig(fig, out_dir, name, panels=panels, loc="lower left")

def lund_graph_tree_plot(graphs, labels=["original","generated","predicted"], out_dir="./Plots/", name="lund_graph_tree", Nexamples=2, seed=0):
    '''
    Representative Lund graphs drawn as trees (force-directed layout, see _tree_layout), in the style of the ATLAS LundNet
    graph figures: each split is a node connected to its parent split, the primary Lund plane is the red chain with arrows
    from the first split. The columns colour the same nodes by delta_R, z and log10(kt), with fixed colour ranges shared by
    all rows. The rows are the samples for each of the Nexamples jets (the same jets as lund_graph_plot for the same seed).
    z is unknown (grey) for ktdr graphs.
    '''
    examples = _representative_jets(graphs, Nexamples, seed)
    features = [("dR", lambda g: np.exp(-g["points"][:, 1]), (0.0, 1.0)),
                ("z", lambda g: g["z"], (0.0, 0.5)),
                ("log10_kt", lambda g: g["points"][:, 0] / np.log(10), (-3.0, 2.0))]
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="lightgrey")

    fig, axs, caxs = make_pads(len(examples)*len(graphs)*len(features), len(features), cbar=1)
    panels = []
    for kk, index in enumerate(examples):
        for jj, gs in enumerate(graphs):
            row = kk*len(graphs) + jj
            g = gs[index]
            pos = _tree_layout(g["parent"])
            for col, (feature, values, vrange) in enumerate(features):
                ax, (cax,) = axs[row*len(features) + col], caxs[row*len(features) + col]

                #Edges child -> parent split, the primary chain in red with arrows away from the first split
                for child in np.flatnonzero(g["parent"] >= 0):
                    parent = g["parent"][child]
                    if g["primary"][child]:
                        ax.annotate("", xy=pos[child], xytext=pos[parent], arrowprops=dict(arrowstyle="-|>", color="red", lw=1.5, mutation_scale=8, shrinkA=3, shrinkB=3), zorder=2)
                    else:
                        ax.plot(pos[[parent, child], 0], pos[[parent, child], 1], color="black", lw=1.0, zorder=1)

                #Nodes coloured by the feature
                ax.scatter(pos[:, 0], pos[:, 1], c=np.ma.masked_invalid(values(g)), cmap=cmap, norm=mcolors.Normalize(*vrange), s=40, edgecolors="white", linewidths=0.6, zorder=3, plotnonfinite=True)
                ax.set_aspect("equal", adjustable="datalim")
                ax.axis("off")

                #Legend and colour bar
                ax.set_title(f"{labels[jj]}, jet {index}")
                ax.plot([], [], color="red", lw=1.5, label=get_label("lund_primary"))
                fig.colorbar(plt.cm.ScalarMappable(norm=mcolors.Normalize(*vrange), cmap=cmap), cax=cax, label=get_label(feature))
                panels.append(f"{labels[jj]}_jet{index}_{feature}")

    save_fig(fig, out_dir, name, panels=panels, loc=(0, -0.15)) #in the margin below, the nodes can be anywhere in the pad

def lund_topology_plot(graphs, results=None, labels=["original","generated","predicted"], out_dir="./Plots/", name="lund_topology"):
    '''
    Topology of the Lund graphs (see helpers_lundtree.graph_topology) with ratios to the original, stores
    results["lundgraph_metrics"] and results["lundgraph_frac_wider_child"] for the first generated sample.
    Observables that need the full tree are skipped for primary-only (ktdr) graphs.
    '''
    names = ["n_splits", "n_primary", "n_secondary_planes", "max_depth", "mean_leaf_depth", "primary_fraction", "split_depth", "edge_dlog_inv_dR", "edge_dlog_kt"]
    integer = ["n_splits", "n_primary", "n_secondary_planes", "max_depth", "split_depth"]

    #Per sample arrays of each observable, per jet for scalars and concatenated for per-split/per-edge arrays
    topologies = [[helpers_lundtree.graph_topology(g) for g in gs] for gs in graphs]
    plots = {}
    for key in names:
        arrays = [np.concatenate([np.atleast_1d(t[key]) for t in ts] + [np.zeros(0)]).astype(float) for ts in topologies]
        arrays = [a[np.isfinite(a)] for a in arrays]
        if all(len(a) > 0 for a in arrays): plots[key] = arrays

    fig, axs, raxs = make_pads(len(plots), ratio=True)
    metrics = [{} for _ in graphs[1:]]
    for ip, (key, arrays) in enumerate(plots.items()):
        lo, hi = min(np.min(a) for a in arrays), max(np.max(a) for a in arrays)
        bins = np.arange(lo-0.5, hi+1.5) if key in integer else 20
        counts, _ = hist_with_ratio(axs[ip], raxs[ip], arrays, labels, LINESTYLES, (lo, hi), key, bins=bins)
        for jj, m in enumerate(metrics): m[key] = hist_metrics(counts[0], counts[jj+1])

    #Children wider than their parent split
    frac_wider = [float(np.mean(a < 0)) for a in plots["edge_dlog_inv_dR"]] if "edge_dlog_inv_dR" in plots else []
    for label, frac in zip(labels, frac_wider): print(f"{label}: fraction of Lund-graph children wider than their parent {frac:.4f}")

    #Save the metrics of each observable, dict over observables of dicts {chi2_dof, JSD, hellinger, TV, ...}
    for jj, ms in enumerate(metrics):
        for key, m in ms.items(): print(f"{labels[jj+1]} lundgraph {key}", " ".join(f"{k} {v:.4g}" for k, v in m.items()))
        if results is not None:
            results[jj]["lundgraph_metrics"]=ms
            if len(frac_wider) > 1: results[jj]["lundgraph_frac_wider_child"]=frac_wider[jj+1]

    save_fig(fig, out_dir, name, panels=list(plots))

# ---------------------------------------------------------------------
# Main validation function which runs all the plots
# ---------------------------------------------------------------------
def generate_validation_samples(models, test_loader, args, results=None, unavailable_model_reasons=None,):
  """
  Generate up to args.validation_size samples with each model, conditioned on the test_loader jets.
  Returns the original inputs, the generated samples per model (None if unavailable), the jet conditioning
  (None without jets) and the reason each model is unavailable (None if available).
  """

  device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device is None else args.device

  with torch.inference_mode():
      # ---------------------------------------------------------------------
      # Preallocated validation storage
      # ---------------------------------------------------------------------
      original = None
      generated = [None for _ in models]

      active_models = [True for _ in models]
      unavailable_reasons = [None for _ in models]

      max_events = min( args.validation_size, test_loader.dataset.n_jets)

      # ---------------------------------------------------------------------
      # Sanity checks
      # ---------------------------------------------------------------------
      for imodel, model in enumerate(models):

        forced_reason = None
        if unavailable_model_reasons is not None and imodel < len(unavailable_model_reasons):
          forced_reason = unavailable_model_reasons[imodel]
        if forced_reason:
          reason = forced_reason
          print(f"Generated plot unavailable for model {imodel}: {reason}.", flush=True)
          active_models[imodel] = False
          unavailable_reasons[imodel] = reason
        elif helpers.model_has_nonfinite_parameters(model):
          reason = "non-finite model parameters"
          print(f"Generated plot unavailable for model {imodel}: {reason}.", flush=True)
          active_models[imodel] = False
          unavailable_reasons[imodel] = reason

      # ---------------------------------------------------------------------
      # Loop over epochs and generate
      # ---------------------------------------------------------------------
      printed_example = False
      on_cuda = str(device).startswith("cuda")
      generate_time = [0.0 for _ in models] #seconds spent in model.generate
      generate_N = [0 for _ in models] #jets generated in that time
      starttime=time.time()
      write_idx = 0
      for batch, X in enumerate(test_loader):
        if write_idx >= max_events:
            break

        #input data
        X, mask, jet=helpers.format_input(X, **helpers.format_input_args(args))

        batch_size = X.shape[0]
        original_seq=X.detach().cpu()

        # Allocate original storage after first batch
        if original is None:
            original = torch.empty( (max_events, *original_seq.shape[1:]), dtype=original_seq.dtype,)
            if jet is not None: jet_list=torch.empty( (max_events, jet.shape[-1]), dtype=jet.dtype,)

        # Store original batch
        end_idx = min( write_idx + batch_size, original.shape[0])
        original[write_idx:end_idx] = original_seq[:end_idx-write_idx]
        if jet is not None: jet_list[write_idx:end_idx] = jet[:end_idx-write_idx]

        #Loop over models
        for imodel, model in enumerate(models):
          if not active_models[imodel]:
            continue

          # Set models
          model.to(device)
          model.eval()

          #Generate the image, the GPU runs asynchronously so wait for it before reading the clock
          try:
              if on_cuda: torch.cuda.synchronize(device)
              starttime_generate=time.time()
              generated_seq = model.generate(out_dimensions=X.shape, c=jet) if args.conditional else model.generate(out_dimensions=X.shape)
              if on_cuda: torch.cuda.synchronize(device)
              generate_time[imodel] += time.time()-starttime_generate
              generate_N[imodel] += batch_size

          except (RuntimeError, ValueError) as err: #ValueError: e.g. VQGPT feature/conditioning mismatch with the tokenizer
            reason = f"generation failed: {err}"
            print(f"Generated plot unavailable for model {imodel}: {reason}", flush=True)
            active_models[imodel] = False
            generated[imodel] = None
            unavailable_reasons[imodel] = reason
            continue

          if not torch.isfinite(generated_seq).all(): #can be a memory hog?
            reason = "generated sequence contains nan/inf"
            print(f"Generated plot unavailable for model {imodel}: {reason}.", flush=True)
            active_models[imodel] = False
            generated[imodel] = None
            unavailable_reasons[imodel] = reason
            continue

          # Allocate generated storage after first successful generation
          if generated[imodel] is None:
              generated[imodel] = torch.empty( (original.shape[0], *generated_seq.shape[1:]), dtype=generated_seq.dtype,)

          # Move only final generated batch to CPU
          generated[imodel][write_idx:end_idx] = generated_seq.detach().cpu()[:end_idx-write_idx]

          if not printed_example:
            print("Input example")
            print(original[0])
            print("Generate example")
            print(generated[imodel][0])
            printed_example = True

          #save some memory quicker between CUDA/pytorch
          del generated_seq
        del original_seq
        del X
        write_idx = end_idx

      full_image_time=(time.time()-starttime)/60
      print("Took %.2f min to load and generate %i images"%(full_image_time,write_idx), flush=True)
      if results: results["full_image_time"]=full_image_time
      if results: results["validate_N"]=write_idx

      #Time of model.generate per jet [ms], amortised over batches of args.batch_size jets. results is the one of the first model
      for imodel, (seconds, N) in enumerate(zip(generate_time, generate_N)):
        if N==0: continue
        single_image_time=1000*seconds/N
        print("Model %i took %.2e ms per image (batches of %i)"%(imodel,single_image_time,args.batch_size), flush=True)
        if results and imodel==0: results["single_image_time"]=single_image_time

      if original is None:
          raise ValueError("No validation batches were plotted")

      jet_list = jet_list if "jet_list" in locals() else None
      return original, generated, jet_list, unavailable_reasons

def validate_unbinned_models(models, test_loader, args, results=None, labels=None, unavailable_model_reasons=None, overwrite_metadata=False):
  """Generate samples with each model, save them to the plot directory and make all validation plots."""
  if labels is None:
    labels = ["original"]
    if len(models) == 1:
      labels.append("generated")
    else:
      labels.extend([f"generated_{ii}" for ii in range(len(models))])

  original, generated, jet_list, unavailable_reasons = generate_validation_samples(models, test_loader, args, results, unavailable_model_reasons)

  #Keep the samples, so the plots can be remade with validate_unbinned.py --from-samples without regenerating
  if not args.validation_samples: args.validation_samples="validation_samples.npz"
  save_validation_samples(args, os.path.join(args.plot_dir, args.validation_samples), original, generated, jet_list, labels, unavailable_reasons)
  plot_validation_samples(args, original, generated, jet_list, labels, unavailable_reasons, results, overwrite_metadata)

def save_validation_samples(args, path, original, generated, jet_list, labels, unavailable_reasons):
  """Store the validation inputs, generated samples and run arguments of validate_unbinned_models in a compressed .npz file."""
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  arrays = {"original": original.numpy(), 
            "labels": np.array(labels, dtype=object),
            "args": np.array(json.dumps(vars(args) if args is not None else {}, default=str)),
            "unavailable_reasons": np.array([r if r is not None else "" for r in unavailable_reasons], dtype=object)}
  for imodel, g in enumerate(generated):
    if g is not None: arrays[f"generated_{imodel}"] = g.numpy()
  if jet_list is not None: arrays["jet_list"] = jet_list.numpy()
  np.savez_compressed(path, **arrays)
  print(f"Saved validation samples to {path}", flush=True)

def load_validation_samples(path):
  """Inverse of save_validation_samples, returns the keyword arguments of plot_validation_samples (except args/results)."""
  data = np.load(path, allow_pickle=True)
  reasons = [r if r else None for r in data["unavailable_reasons"].tolist()]
  return {
      "original": torch.from_numpy(data["original"]),
      "generated": [torch.from_numpy(data[f"generated_{i}"]) if f"generated_{i}" in data else None for i in range(len(reasons))],
      "jet_list": torch.from_numpy(data["jet_list"]) if "jet_list" in data else None,
      "labels": data["labels"].tolist(),
      "unavailable_reasons": reasons,
      "saved_args": json.loads(str(data["args"])) if "args" in data else {},
  }

def combine_validation_samples(runs, labels):
  """
  Combine [(args, samples), ...] of several runs, with samples from load_validation_samples, into the arguments of plot_validation_samples
  which overlays them. The target is the original of the first run, and all are cut to the same number of jets. Runs with a different
  input format or preprocessing are compared through their constituent 4-vectors, so without the plots specific to one format.
  """
  args = argparse.Namespace(**vars(runs[0][0]))
  targets = {(run_args.test_file, run_args.num_constituents) for run_args, _ in runs}
  if len(targets) > 1: print(f"WARNING: different test files or numbers of constituents {targets}, using the target of {labels[0]}", flush=True)

  #The original of the first run, then one generated sample per run, each with its own jets and arguments
  Njet = min(len(samples["original"]) for _, samples in runs)
  inputs = [(args, runs[0][1]["original"], runs[0][1]["jet_list"])] + [(run_args, samples["generated"][0], samples["jet_list"]) for run_args, samples in runs]
  arrays = [X if X is None else X[:Njet] for _, X, _ in inputs]
  jet_list = [jets if jets is None else jets[:Njet] for _, _, jets in inputs]

  if len({(run_args.input_format, run_args.preprocess) for run_args, _ in runs}) > 1:
    arrays = [X if X is None else helpers.make_constituents(X, jets, run_args.input_format, run_args.preprocess) for (run_args, _, _), X, jets in zip(inputs, arrays, jet_list)]
    args.input_format, args.preprocess = "4vec", None

  reasons = [samples["unavailable_reasons"][0] for _, samples in runs]
  return {"args": args, "original": arrays[0], "generated": arrays[1:], "jet_list": jet_list, "labels": ["original"]+labels, "unavailable_reasons": reasons}

def plot_validation_samples(args, original, generated, jet_list, labels, unavailable_reasons, results=None, overwrite_metadata=False):
  """
  Make all validation plots from the original and generated samples, see validate_unbinned_models. Every generated sample is
  overlaid on the same pads. jet_list is shared by all samples, or a list with one for the original and one per generated sample.
  results is the dictionary of the first generated sample, or a list with one dictionary per generated sample.
  """
  with torch.inference_mode():
    active_labels = [labels[0]]
    active_labels.extend( labels[imodel + 1] for imodel, g in enumerate(generated) if g is not None and imodel + 1 < len(labels))
    unavailable_notes = [ ( labels[imodel + 1] if imodel + 1 < len(labels) else f"generated_{imodel}", reason,) for imodel, reason in enumerate(unavailable_reasons) if reason is not None ]

    active_labels = [get_label(label) for label in active_labels]

    #Save some dim info
    Njet=original.shape[0]
    Nconst=original.shape[1]

    #One jet_list per sample and one results per generated sample, then leave out the unavailable ones
    if overwrite_metadata and results is None: results={}
    if results is not None and not isinstance(results, list): results=[results]+[{} for _ in generated[1:]]
    jet_lists = jet_list if isinstance(jet_list, list) else [jet_list]*(1+len(generated))
    jet_lists = jet_lists[:1] + [jets for jets, g in zip(jet_lists[1:], generated) if g is not None]
    if results is not None: results = [res for res, g in zip(results, generated) if g is not None]
    generated = [g for g in generated if g is not None]
    if len(generated)==0:
      print("No generated samples available, skipping the validation plots", flush=True)
      return

    #Make flat lists for plots, now is of dimension [N plot, Njet*Nconst , N features]
    original_np = original.numpy() #numpy shares memory but can delete original if want
    generated_np = [g.numpy() for g in generated]
    if args.input_format=="lundtree":
      #Physical [features..., split] tokens without the context columns
      to_physical = lambda t: helpers_lundtree.physical_tokens(t).astype(t.dtype)
      original_np = to_physical(original_np)
      generated_np = [to_physical(g) for g in generated_np]
    plot_inputs = [original_np] + generated_np
    if not args.preprocess: fix_badjets(args, plot_inputs, results) #if want to fix the badjets
    flat_plot_inputs = [p.reshape(-1,p.shape[-1]) for p in plot_inputs]

    # ---------------------------------------------------------------------
    # Undo pre-processing
    # ---------------------------------------------------------------------
    if args.preprocess:
      #make plot of original regression
      projection_plot(
        args,
        flat_plot_inputs,
        labels=active_labels,
        out_dir=args.plot_dir,
        name="projection_preprocess",
        feature_labels=PROJECTION_LABELS.get(args.input_format, []),
        xlabel_suffix=" (preprocessed)",
        unavailable_notes=unavailable_notes,
        results=results,
      )

      #Clear memory and remake
      del original_np
      for g in generated_np: del g
      for p in plot_inputs: del p

      original_np=helpers.undo_preprocess(original,args.input_format,args.preprocess).numpy()
      generated_np = [helpers.undo_preprocess(g,args.input_format,args.preprocess).numpy() for g in generated]
      plot_inputs = [original_np] + generated_np
      fix_badjets(args, plot_inputs, results) #if want to fix the badjets
      flat_plot_inputs = [p.reshape(-1,p.shape[-1]) for p in plot_inputs]

      #make a quick dump
      print("Input example removing preprocess")
      print(original_np[0])
      print("Generate example removing preprocess")
      print(generated_np[0][0])

    # ---------------------------------------------------------------------
    # Do some steps for lund-tree first
    # ---------------------------------------------------------------------
    if args.input_format=="lundtree":
      lundtree_projection_plot(
          args,
          flat_plot_inputs,
          labels=active_labels,
          out_dir=args.plot_dir,
          name="projection_treeformat",
          unavailable_notes=unavailable_notes,
          results=results,
      )

      #Reconstruct the constituent 4-vectors for the jet-level plots, the jet direction and pT come from the conditioning jet
      summaries = [helpers_lundtree.summarize_trees(p, jets.numpy().astype(np.float64)[:, :3]) for p, jets in zip(plot_inputs, jet_lists)]
      for jj, (summary, label) in enumerate(zip(summaries, active_labels)):
        print(f"{label}: {summary['failed']}/{len(summary['tokens'])} trees could not be reconstructed", flush=True)
        if results and jj>0: results[jj-1]["frac_unreconstructed"] = summary["failed"]/len(summary["tokens"])
      constituent_inputs = [summary["constituents"] for summary in summaries]
      lund_graphs, lund_inputs, lund_full_inputs=[summary["graphs"] for summary in summaries], [summary["primary"] for summary in summaries], [summary["full"] for summary in summaries]

    # ---------------------------------------------------------------------
    # Make the plots related to 4-vectors
    # ---------------------------------------------------------------------
    if args.input_format=="4vec":
        constituent_inputs=plot_inputs

    if args.input_format=="relvec":
      #make also the relvec plot in this case
      projection_plot(
          args,
          flat_plot_inputs,
          labels=active_labels,
          out_dir=args.plot_dir,
          name="projection_relvec",
          feature_labels=PROJECTION_LABELS["relvec"],
          unavailable_notes=unavailable_notes,
          results=results,
      )

      #Clear memory and remake
      for p in plot_inputs: del p

      original_np=helpers.make_absolute_constituents(original_np,jet_lists[0].numpy())
      generated_np = [helpers.make_absolute_constituents(g,jets.numpy()) for g, jets in zip(generated_np, jet_lists[1:])]
      plot_inputs = [original_np] + generated_np

      constituent_inputs=plot_inputs

    if args.input_format!="ktdr":
        flat_constituent_inputs = [p.reshape(-1,p.shape[-1]) for p in constituent_inputs]

        projection_plot(
          args,
          flat_constituent_inputs,
          labels=active_labels,
          out_dir=args.plot_dir,
          name="projection_4vec",
          feature_labels=PROJECTION_LABELS["4vec"],
          unavailable_notes=unavailable_notes,
          results=results,
        )

        EEC_plot(
          constituent_inputs,
          results,
          labels=active_labels,
          out_dir=args.plot_dir,
        )

        E3C_plot(
          constituent_inputs,
          results,
          labels=active_labels,
          out_dir=args.plot_dir,
        )

        highlevel_plot(
          constituent_inputs,
          results,
          labels=active_labels,
          out_dir=args.plot_dir,
        )

    # ---------------------------------------------------------------------
    # Make the plots related to Lund-plane
    # ---------------------------------------------------------------------
    #If 4-vec input recalculate the lund-plane
    #Lund graphs and the primary (lund_inputs) and full (lund_full_inputs) Lund plane, the primary plane is the
    #hard-branch subset of the full tree so both come from one tree per jet. ktdr only has the primary chain.
    #For lundtree made already above
    if args.input_format == "ktdr":
      lund_inputs = flat_plot_inputs
      lund_graphs = [[helpers_lundtree.lund_chain_graph(points) for points in p] for p in plot_inputs]
    elif args.input_format != "lundtree":
      #Free up some memory
      for p in plot_inputs: del p
      for p in flat_plot_inputs: del p

      #remake the lund-tree, once per jet
      starttime=time.time()
      lund_graphs, lund_inputs, lund_full_inputs = [], [], []
      for jets in [original_np] + generated_np:
        graphs, primary, full = helpers.make_lund_graphs(jets)
        lund_graphs.append(graphs)
        lund_inputs.append(primary)
        lund_full_inputs.append(full)
      print("Took %.2f min to make the lund-trees for %i jets per sample"%((time.time()-starttime)/60,original_np.shape[0]), flush=True)

      #Clear up more memory
      del original_np
      for g in generated_np: del g

    #Projections of the primary and the full Lund plane (for ktdr the primary plane is already the projection plot)
    if args.input_format != "ktdr":
      for name, inputs in (("projection_lund_primary", lund_inputs), ("projection_lund_full", lund_full_inputs)):
        projection_plot(
            args,
            inputs,
            labels=active_labels,
            out_dir=args.plot_dir,
            name=name,
            feature_labels=PROJECTION_LABELS["ktdr"],
            unavailable_notes=unavailable_notes,
            results=results,
        )

    lund_plot(
        lund_inputs,
        Njet=Njet,
        labels=active_labels,
        out_dir=args.plot_dir,
        hist2d_xrange=args.hist2d_xrange,
        hist2d_yrange=args.hist2d_yrange,
        hist2d_bins=args.hist2d_bins,
        hist2d_shape=args.hist2d_shape,
        unavailable_notes=unavailable_notes,
        name="lund_primary",
        title=get_label("lund_primary"),
    )

    lund_plot_ratio(
        lund_inputs,
        results=results,
        Njet=Njet,
        labels=active_labels,
        out_dir=args.plot_dir,
        hist2d_xrange=args.hist2d_xrange,
        hist2d_yrange=args.hist2d_yrange,
        hist2d_bins=args.hist2d_bins,
        hist2d_shape=args.hist2d_shape,
        unavailable_notes=unavailable_notes,
        min_reference_count=args.hist_ratio_min_count,
        max_abs_diff=args.hist_ratio_vmax,
        name="lund_primary_ratio",
        title=get_label("lund_primary"),
    )

    #Full Lund plane, every split of the tree (not available for ktdr)
    if args.input_format != "ktdr":
      lund_plot(
          lund_full_inputs,
          Njet=Njet,
          labels=active_labels,
          out_dir=args.plot_dir,
          hist2d_xrange=args.hist2d_xrange,
          hist2d_yrange=args.hist2d_yrange,
          hist2d_bins=args.hist2d_bins,
          hist2d_shape=args.hist2d_shape,
          unavailable_notes=unavailable_notes,
          name="lund_full",
          title=get_label("lund_full"),
      )

      lund_plot_ratio(
        lund_full_inputs,
        results=results,
        Njet=Njet,
        labels=active_labels,
        out_dir=args.plot_dir,
        hist2d_xrange=args.hist2d_xrange,
        hist2d_yrange=args.hist2d_yrange,
        hist2d_bins=args.hist2d_bins,
        hist2d_shape=args.hist2d_shape,
        unavailable_notes=unavailable_notes,
        min_reference_count=args.hist_ratio_min_count,
        max_abs_diff=args.hist_ratio_vmax,
        name="lund_full_ratio",
        title=get_label("lund_full"),
    )

    #Representative Lund-tree graphs and their topology
    lund_graph_plot(lund_graphs, labels=active_labels, out_dir=args.plot_dir, seed=args.seed)
    lund_graph_tree_plot(lund_graphs, labels=active_labels, out_dir=args.plot_dir, seed=args.seed)
    lund_topology_plot(lund_graphs, results, labels=active_labels, out_dir=args.plot_dir)

    if overwrite_metadata:
        helpers.update_result_metadata(args, results[0])
