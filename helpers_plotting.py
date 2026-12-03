import os,sys
import json
import time
import inspect
#os.environ.setdefault("MPLCONFIGDIR", os.path.join("/tmp", f"matplotlib-{os.environ.get('USER', 'user')}"))
#os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import numpy as np
import awkward as ak
import math
import re
import textwrap
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker

import fastjet

import torch

import helpers
import helpers_lundtree
import helpers_classifier

# ---------------------------------------------------------------------
# Support functions
# ---------------------------------------------------------------------
def _parse_caption_fields(label):
    text = str(label).replace("\n", " ")
    fields = {}
    parts = str(label).splitlines()
    if len(parts) > 0:
        first_tokens = parts[0].split()
        if len(first_tokens) > 0:
            fields["model"] = first_tokens[0]

    # Captions for intermediate checkpoints can include both the plotted
    # checkpoint and the run's best epoch, e.g. "model ep 1 best ep 7".
    # The comparison title should describe the plotted stage first.
    match = re.search(r"(?<!best )\bep\s+\d+", text)
    if match:
        fields["checkpoint"] = match.group(0)
    else:
        match = re.search(r"\bbest ep\s+\d+", text)
        if match:
            fields["checkpoint"] = match.group(0)

    for key, pattern, label_text in (
        ("bs", r"\bbs\s+([^\s]+)", "bs"),
        ("lr", r"\blr\s+([^\s]+)", "lr"),
        ("tot", r"\btot\s+([^\s]+)", "tot"),
        ("min_lr", r"\bmin lr\s+([^\s]+)", "min lr"),
        ("lr_f", r"\blr_f\s+([^\s]+)", "lr_f"),
        ("start_ep", r"\bstart ep\s+([^\s]+)", "start ep"),
    ):
        match = re.search(pattern, text)
        if match:
            fields[key] = f"{label_text} {match.group(1)}"

    sched_match = re.search(r"\bsched\s+(.+?)(?:\s+start ep|\s+lr_f|\s+min lr|$)", text)
    if sched_match:
        fields["sched"] = f"sched {sched_match.group(1).strip()}"
    elif "cos damping" in text:
        fields["sched"] = "sched cos damping"
    elif "cosine" in text:
        fields["sched"] = "sched cosine"
    elif "plateau" in text:
        fields["sched"] = "sched plateau"

    return fields

def _caption_comparison(labels, first_run_idx=1):
    run_labels = list(labels[first_run_idx:])
    field_order = ["model", "checkpoint", "bs", "lr", "tot", "sched", "start_ep", "lr_f", "min_lr"]
    parsed = [_parse_caption_fields(label) for label in run_labels]

    common = []
    diff_labels = []
    for idx, fields in enumerate(parsed):
        items = []
        for key in field_order:
            values = [item.get(key) for item in parsed]
            present_values = [value for value in values if value not in (None, "")]
            if len(present_values) == len(parsed) and len(set(present_values)) == 1:
                continue
            if fields.get(key):
                items.append(fields[key])
        diff_labels.append("\n".join(items) if items else f"run {idx + 1}")

    if parsed:
        for key in field_order:
            values = [item.get(key) for item in parsed]
            present_values = [value for value in values if value not in (None, "")]
            if len(present_values) == len(parsed) and len(set(present_values)) == 1:
                common.append(present_values[0])

    return diff_labels, common

def _plot_note_from_common(common_items, unavailable_notes=None):
    note_lines = []
    if common_items:
        note_lines.append("Plot: " + "; ".join(common_items))
    if unavailable_notes:
        note_lines.extend(
            f"{str(label).replace(chr(10), ' ')}: unavailable ({reason})"
            for label, reason in unavailable_notes
        )
    return note_lines

def _wrapped_note(note_lines, width=150):
    if not note_lines:
        return ""
    return "\n".join(textwrap.wrap(" | ".join(note_lines), width=width, break_long_words=False))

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

def store_hist_metrics(results, prefix, metrics):
    '''Store the hist_metrics of one comparison as results[prefix_chi2_dof], results[prefix_JSD], etc. and print them'''
    print(prefix, " ".join(f"{key} {value:.4g}" for key, value in metrics.items()))
    if results is None: return
    for key in ["chi2_dof", "JSD", "hellinger", "TV"]:
        results[f"{prefix}_{key}"] = metrics[key]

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
        if results: results["frac_bad"]=N_badconst/(jets.shape[0]*jets.shape[1]*jets.shape[2])
        print("frac_badconst %0.3e % 0.3e"%(N_badconst/(jets.shape[0]*jets.shape[1]*jets.shape[2]),N_badjets/(jets.shape[0]*jets.shape[1])))

        #mask if wanr
        if args.mask_bad:
            jets[mask_badconst] = -1

def hist_with_ratio(ax, rax, data_list, labels, linestyles, bin_range, xlabel, bins=20, ratio_ylim=(0.0, 2.0), weights=None, sumw2_ref=None):
    '''
    Histograms of data_list on ax, and their ratio to data_list[0] on rax (placed underneath).
    The grey band on the ratio panel is the uncertainty of the reference: Poisson, or sqrt(sumw2_ref) for weighted histograms.
    bins is a number of equal bins over bin_range, or an array of bin edges. weights is an optional list of per-entry weights
    for each dataset (e.g. pre-filled histograms passed as bin centres weighted by their contents).
    '''
    edges = np.asarray(bins, dtype=float) if np.ndim(bins) else np.linspace(bin_range[0], bin_range[1], bins + 1)

    #Make main histogram
    counts = [ax.hist(d, bins=edges, weights=None if weights is None else weights[jj], histtype="step", color=f"C{jj}", linestyle=linestyles[jj], label=labels[jj])[0] for jj, d in enumerate(data_list)]

    #Make the ratio pannel
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = counts[0]
        rel_err = np.sqrt(ref if sumw2_ref is None else sumw2_ref) / ref
        rax.stairs(1 + rel_err, edges, baseline=1 - rel_err, fill=True, color="grey", alpha=0.3, lw=0)
        for jj, n in enumerate(counts): rax.stairs(n / ref, edges, color=f"C{jj}", linestyle=linestyles[jj])

    #Plot style
    ax.set_ylabel("Counts")
    ax.set_yscale("log")
    ax.legend()
    #ax.tick_params(labelbottom=False)
    ax.tick_params(axis="both", which="both", direction="in", top=True, right=True, labelbottom=False)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())

    rax.axhline(1.0, color="grey", lw=0.8)
    rax.set_ylim(*ratio_ylim)
    #rax.set_ylabel(f"Ratio to\n{labels[0]}")
    rax.set_ylabel("Ratio")
    rax.set_xlabel(xlabel)
    rax.set_xlim(edges[0], edges[-1])
    rax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
    rax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    return counts, edges

# ---------------------------------------------------------------------
# Loss learning rate plots
# ---------------------------------------------------------------------
def loss_plot(loss_train,loss_test,out_dir="./Plots/"):

  if not os.path.exists(out_dir):
    os.makedirs(out_dir)

  train_arr = np.asarray(loss_train, dtype=float)
  test_arr = np.asarray(loss_test, dtype=float)
  n_epochs = min(len(train_arr), len(test_arr))
  train_arr = train_arr[:n_epochs]
  test_arr = test_arr[:n_epochs]
  finite = np.isfinite(train_arr) & np.isfinite(test_arr)
  truncated = False
  if np.any(~finite):
    first_bad = int(np.argmax(~finite))
    train_arr = train_arr[:first_bad]
    test_arr = test_arr[:first_bad]
    n_epochs = first_bad
    truncated = True

  epochs=range(1, n_epochs + 1)

  #Move to delta-loss if negative values
  min_train=np.min(train_arr)
  min_test=np.min(test_arr)
  if min_train<0 or min_test<0:
      min_total=min(min_train,min_test)-1
      train_arr-=min_total
      test_arr-=min_total

  fig,ax = plt.subplots(figsize=(6.0, 4.0))
  if n_epochs > 0:
    ax.plot(epochs, train_arr, marker="o", label="Train")
    ax.plot(epochs, test_arr, marker="o", label="Test")
  if truncated:
    ax.text( 0.5, 0.5, f"Loss history truncated at epoch {n_epochs}\nnext epoch contains nan/inf", ha="center", va="center", transform=ax.transAxes, fontsize=9,)
  ax.legend()
  ax.set_xlabel("Epoch")
  ax.set_ylabel("Loss")
  if min_train<0 or min_test<0:
      ax.set_ylabel("Delta*Loss+1")
  ax.set_yscale("log")
  ax.grid(True)
  fig.savefig(os.path.join(out_dir,"loss_vs_epoch.png"))
  fig.savefig(os.path.join(out_dir,"loss_vs_epoch.pdf"))
  plt.close(fig)

  print(f"Plotting loss to {out_dir}/loss_vs_epoch.pdf")

def lr_plot(lr_history, out_dir=""):
    if lr_history is None or len(lr_history) == 0:
        return
    fig = plt.figure(figsize=(6.0, 4.0))
    plt.plot(range(1, len(lr_history) + 1), lr_history, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate vs Epoch")
    plt.grid(True)
    fig.savefig(os.path.join(out_dir, "lr_vs_epoch.png"))
    fig.savefig(os.path.join(out_dir, "lr_vs_epoch.pdf"))
    plt.close(fig)
    print(f"Plotting learning rate to {out_dir}/lr_vs_epoch.pdf")

# ---------------------------------------------------------------------
# Main plots
# ---------------------------------------------------------------------
# x-axis labels of each feature in the flat inputs, per input format
PROJECTION_LABELS = {
    "ktdr": [r"$\log(k_t)$", r"$\log(1/\Delta R)$"],
    "4vec": [r"$E$ [GeV]", r"$p_x$ [GeV]", r"$p_y$ [GeV]", r"$p_z$ [GeV]"],
    "relvec": [r"$p_T$ fraction", r"$\Delta\eta$", r"$\Delta\phi$"],
}

def projection_plot(args, inputs,labels=["original","generated","predicted"],out_dir="./Plots/", name="projection", unavailable_notes=None, feature_labels=None, results=None):

    #Make ouput directory if needed
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    linestyles=["-","--","-.",":"]

    #Get ranges
    Ndim=inputs[0].shape[1]
    Nin=len(inputs)
    mins=np.full(Ndim, np.inf)
    maxs=np.full(Ndim, -np.inf)
    for ii in range(Ndim):
        for jj in range(Nin):
            mins[ii]=min(mins[ii],np.min(inputs[jj][:,ii]))
            maxs[ii]=max(maxs[ii],np.max(inputs[jj][:,ii]))

    #make plot, one row per feature
    fig, axs = plt.subplots(Ndim,1,figsize=(8.0,max(8.0,2.4*Ndim)),constrained_layout=True)
    if Ndim==1: axs=[axs]
    metrics=[]
    for ii in range(Ndim):
        counts=[]
        for jj in range(Nin):
            counts.append(axs[ii].hist(inputs[jj][:,ii],bins=20,range=[mins[ii],maxs[ii]],histtype="step",density=False,linestyle=linestyles[jj],label=labels[jj])[0])
        if Nin>1: metrics.append(hist_metrics(counts[0], counts[1]))
        if ii==0: axs[0].legend()
        axs[ii].set_yscale("log")
        axs[ii].set_xlabel(feature_labels[ii] if feature_labels is not None and ii < len(feature_labels) else f"feature {ii}")
        axs[ii].set_ylabel("Counts")

    #Add some notes if needed
    if unavailable_notes:
        note_text = "Unavailable:\n" + "\n".join(f"{label}: {reason}" for label, reason in unavailable_notes)
        fig.text(0.98, 0.5, note_text, ha="right", va="center", fontsize=8)

    #Save the metrics of each marginal, list over features of dicts {chi2_dof, JSD, hellinger, TV, ...}
    for ii, m in enumerate(metrics): print(f"{name} feature {ii}", " ".join(f"{key} {value:.4g}" for key, value in m.items()))
    if results is not None and metrics: results[name+"_metrics"]=metrics

    #Classifier two-sample test on the full Ndim rows, if requested
    if args is not None and getattr(args, "c2st", False) and Nin>1: helpers_classifier.c2st(inputs, args, results, labels=labels, out_dir=out_dir, name=name)

    fig.savefig(os.path.join(out_dir,name+".png"))
    fig.savefig(os.path.join(out_dir,name+".pdf"))
    plt.close(fig)
    print(f"Plotting projections to {out_dir}/{name}.pdf")

def lundtree_projection_plot(args, inputs, labels=["original","generated","predicted"], out_dir="./Plots/", name="projection", unavailable_notes=None, results=None):
    """
    Projections of flat physical lund-tree tokens [Ntokens, Nfeat+1]. Each feature is histogrammed over splitting nodes only
    (leaves and padding carry placeholder values), and a separate panel compares the fraction of split, leaf and padding tokens.
    """
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    linestyles=["-","--","-.",":"]
    Nfeat=len(helpers_lundtree.FEATURE_LABELS)
    feature_labels=helpers_lundtree.FEATURE_LABELS
    splits=[p[p[:,-1]==1] for p in inputs]

    fig, axs = plt.subplots(Nfeat+1,1,figsize=(8.0,2.4*(Nfeat+1)),constrained_layout=True)

    #Feature shapes of the splitting nodes, normalized per split (the node-type panel compares the number of splits)
    for ii in range(Nfeat):
        circular = ii == helpers_lundtree.VARPHI
        lo,hi = (-np.pi,np.pi) if circular else (min(np.min(p[:,ii]) for p in splits), max(np.max(p[:,ii]) for p in splits))
        for jj,p in enumerate(splits):
            axs[ii].hist(p[:,ii],bins=40,range=[lo,hi],density=True,histtype="step",linestyle=linestyles[jj],label=labels[jj])
        if circular:
            axs[ii].set_ylim(bottom=0) #nearly flat, a log axis would exaggerate few-percent differences
        else:
            axs[ii].set_yscale("log")
        axs[ii].set_xlabel(feature_labels[ii]+" (splitting nodes)")
        axs[ii].set_ylabel("Density per split")
    axs[0].legend()

    #Node-type proportions over all tokens
    ax=axs[-1]
    for jj,p in enumerate(inputs):
        ax.hist(p[:,-1],bins=[-1.5,-0.5,0.5,1.5],weights=np.full(len(p),1/len(p)),histtype="step",linestyle=linestyles[jj],label=labels[jj])
    ax.set_xticks([-1,0,1],["padding","leaf","split"])
    ax.set_xlabel("node type")
    ax.set_ylabel("Fraction of tokens")
    ax.legend()

    if unavailable_notes:
        note_text = "Unavailable:\n" + "\n".join(f"{label}: {reason}" for label, reason in unavailable_notes)
        fig.text(0.98, 0.5, note_text, ha="right", va="center", fontsize=8)

    #Classifier two-sample test on the full token rows (features and split flag), if requested
    if args is not None and getattr(args, "c2st", False) and len(inputs)>1: helpers_classifier.c2st(inputs, args, results, labels=labels, out_dir=out_dir, name=name)

    fig.savefig(os.path.join(out_dir,name+".png"))
    fig.savefig(os.path.join(out_dir,name+".pdf"))
    plt.close(fig)
    print(f"Plotting projections to {out_dir}/{name}.pdf")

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
    title="Lund Plane Distribution",
):
    #Sanity check input size
    Nin=len(inputs)
    Ndim=inputs[0].shape[1]
    if Ndim!=2:
        raise ValueError("Gave more then 2D inputs to lund-plot")

    #Get some plotting stuff
    unavailable_notes = unavailable_notes or []
    Nplots = Nin + len(unavailable_notes)
    use_compared_titles = Nplots > 1
    diff_labels, common_items = _caption_comparison(labels, first_run_idx=1) if use_compared_titles else ([], [])

    #Make ouput directory if needed
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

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
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.0 * ncols + 1.0, 4.4 * nrows + 0.6), squeeze=False,)
    flat_axs = axs.ravel()
    used_axs = flat_axs[:Nplots]

    #make plot
    last_hist = None
    for jj in range(Nin):
        ax = used_axs[jj]

        # Plot 2D histogram
        last_hist = ax.hist2d(inputs[jj][:, 1], inputs[jj][:, 0], range=[x_range, y_range], bins=hist2d_bins, cmap="Blues", norm="log", weights=np.full((len(inputs[jj][:, 0])), 1/Njet))

        # Add titles and labels
        if use_compared_titles:
            if jj == 0:
                panel_label = "original"
            elif jj - 1 < len(diff_labels):
                panel_label = diff_labels[jj - 1]
            else:
                panel_label = f"run {jj}"
        else:
            panel_label = str(labels[jj]) if jj < len(labels) else f"sample_{jj}"
        ax.set_title(panel_label, pad=8, fontsize=10)

        # Axis labels
        ax.set_xlabel(r"$\log(1/\Delta R)$")
        ax.set_ylabel(r"$\log(k_t)$")

    #If instead of plot filling in with a text saying not available
    for offset, (label, reason) in enumerate(unavailable_notes):
        ax = used_axs[Nin + offset]
        ax.set_title(label)
        ax.text(0.5, 0.5, f"Plot unavailable\n{reason}", ha="center", va="center", transform=ax.transAxes, fontsize=10, wrap=True,)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_visible(False)

    # Add colorbar to last hist
    if last_hist is not None:
      cbar = fig.colorbar(last_hist[3], ax=used_axs.tolist(), fraction=0.022, pad=0.055)
      cbar.set_label("N/N(jets)")

    #Add label
    fig.suptitle(title, fontsize=14, y=0.985)
    caption_lines = _plot_note_from_common(common_items, unavailable_notes)
    bottom_margin = 0.13 if caption_lines else 0.09
    fig.subplots_adjust(left=0.08, right=0.88, bottom=bottom_margin, top=0.90, wspace=0.30, hspace=0.55)
    if caption_lines: fig.text(0.08, 0.025, _wrapped_note(caption_lines, width=150), ha="left", va="bottom", fontsize=8,)

    # Save
    fig.savefig(os.path.join(out_dir, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Plotting lund-plot to {out_dir}/{name}.pdf")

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
    title="Lund Plane Fractional Difference",
):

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
    use_compared_titles = Nplots > 1
    diff_labels, common_items = _caption_comparison(labels, first_run_idx=1) if use_compared_titles else ([], [])
    comparison_labels = diff_labels if len(diff_labels) > 0 else labels[1:]

    #Make ouput directory if needed
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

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
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.0 * ncols + 1.0, 4.4 * nrows + 0.6), squeeze=False,)
    flat_axs = axs.ravel()
    used_axs = flat_axs[:Nplots]

    #make reference hist
    reference_counts, x_edges, y_edges = np.histogram2d(inputs[0][:, 1], inputs[0][:, 0], range=[x_range, y_range], bins=hist2d_bins)
    populated_reference = reference_counts >= max(1, int(min_reference_count))

    #Now make the ratio hist
    ratio_maps = []
    for arr in inputs[1:]:
        comparison_counts, _, _ = np.histogram2d(arr[:, 1], arr[:, 0], range=[x_range, y_range], bins=hist2d_bins)
        ratio_map = np.full_like(comparison_counts, np.nan, dtype=float)
        np.divide(reference_counts - comparison_counts, reference_counts, out=ratio_map, where=populated_reference & (reference_counts > 0.0),)
        ratio_maps.append(ratio_map)

    #Add some maxes to the changes
    vmax = _symmetric_limit(ratio_maps, fallback=1.0)
    if max_abs_diff is not None and max_abs_diff > 0:
        vmax = min(vmax, float(max_abs_diff))
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad(color="#d9d9d9")

    #make plot
    last_image = None
    for jj, ratio_map in enumerate(ratio_maps):
        ax = used_axs[jj]
        last_image = ax.imshow(ratio_map.T, origin="lower", extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]], aspect="auto", cmap=cmap, norm=norm,)
        ax.set_title(comparison_labels[jj] if jj < len(comparison_labels) else f"sample_{jj + 1}", pad=8, fontsize=10)
        ax.set_xlabel(r"$\log(1/\Delta R)$")
        ax.set_ylabel(r"$\log(k_t)$")

    #If instead of plot filling in with a text saying not available
    for offset, (label, reason) in enumerate(unavailable_notes):
        ax = used_axs[Nin-1 + offset]
        ax.set_title(label)
        ax.text(0.5, 0.5, f"Plot unavailable\n{reason}", ha="center", va="center", transform=ax.transAxes, fontsize=10, wrap=True,)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_visible(False)

    # Add colorbar to last hist
    if last_image is not None:
        cbar = fig.colorbar(last_image, ax=used_axs.tolist(), fraction=0.022, pad=0.055, extend="both")
        cbar.set_label(r"$(original - generated) / original$")

    #Add label
    fig.suptitle(title, fontsize=14, y=0.985)
    note_lines = _plot_note_from_common(common_items, unavailable_notes)
    note_lines.append(f"Masked original bins with < {max(1, int(min_reference_count))} entries; color clipped at +/- {vmax:.3g}")
    bottom_margin = 0.13 if note_lines else 0.09
    fig.subplots_adjust(left=0.08, right=0.88, bottom=bottom_margin, top=0.90, wspace=0.30, hspace=0.55)
    if note_lines:
        fig.text(0.08, 0.025, _wrapped_note(note_lines, width=150), ha="left", va="bottom", fontsize=8,)

    #Save some metrics
    store_hist_metrics(results, name, hist_metrics(reference_counts, comparison_counts)) #unweighted counts, sumw2 = counts
    if results is not None: results[f"{name}_mean_diff"]=(ratio_map[~np.isnan(ratio_map)]**2).mean()
    print("lund_mean_diff",(ratio_map[~np.isnan(ratio_map)]**2).mean())

    #save
    fig.savefig(os.path.join(out_dir, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Plotting lund-plot to {out_dir}/{name}.pdf")


def EEC_plot(plot_inputs, results=None, labels=["original","generated","predicted"], out_dir="./Plots/", chunk_size=1000,):
    '''
    EEC(R) = 1/pt(jet) sum pt_i pt_j delta(R - R_ij)
    Drawn twice: linear R bins (EEC) and logarithmic R bins (EEC_logx), the latter divided by each bin's width in R.
    '''
    linestyles=["-","--","-.",":"]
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

    store_hist_metrics(results, "EEC", hist_metrics(EEC["EEC"][0], EEC["EEC"][1], EEC_w2["EEC"][0], EEC_w2["EEC"][1]))

    #Plot the filled histograms with a ratio panel, as bin centres weighted by their contents
    for name, edges in binnings.items():
        fig, (ax, rax) = plt.subplots(2, 1, figsize=(8.0,8.0), sharex=True, height_ratios=[3, 1], gridspec_kw={"hspace": 0.0})
        centres = [0.5*(edges[:-1] + edges[1:]) for _ in EEC[name]]
        hist_with_ratio(ax, rax, centres, labels, linestyles, None, "R", bins=edges, weights=EEC[name], sumw2_ref=EEC_w2[name][0])
        ax.set_ylabel("EEC(R)")
        if name == "EEC_logx": ax.set_xscale("log")
        fig.savefig(os.path.join(out_dir,name+".png"))
        fig.savefig(os.path.join(out_dir,name+".pdf"))
        plt.close(fig)
        print(f"Plotting EEC to {out_dir}/{name}.pdf")

    return

def E3C_plot(plot_inputs, results=None, labels=["original","generated","predicted"], out_dir="./Plots/", max_triplets=2e7,):
    '''
    Projected 3-point energy correlator, same conventions as EEC_plot:
    E3C(R_L) = 1/pt(jet)^3 sum_{i<j<k} pt_i pt_j pt_k delta(R_L - max(R_ij, R_ik, R_jk))
    The triplets are [Njet, Nconst, Nconst, Nconst], so jets are processed in chunks of similar multiplicity,
    trimmed to the largest multiplicity in the chunk and holding about max_triplets entries.
    Drawn twice: linear R_L bins (E3C) and logarithmic R_L bins (E3C_logx), the latter divided by each bin's width in R_L.
    '''
    linestyles=["-","--","-.",":"]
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
    store_hist_metrics(results, "E3C", hist_metrics(E3C["E3C"][0], E3C["E3C"][1], E3C_w2["E3C"][0], E3C_w2["E3C"][1]))

    #Plot the filled histograms with a ratio panel, as bin centres weighted by their contents
    for name, edges in binnings.items():
        fig, (ax, rax) = plt.subplots(2, 1, figsize=(8.0,8.0), sharex=True, height_ratios=[3, 1], gridspec_kw={"hspace": 0.0})
        centres = [0.5*(edges[:-1] + edges[1:]) for _ in E3C[name]]
        hist_with_ratio(ax, rax, centres, labels, linestyles, None, r"$R_L$", bins=edges, weights=E3C[name], sumw2_ref=E3C_w2[name][0])
        ax.set_ylabel(r"E3C($R_L$)")
        if name == "E3C_logx": ax.set_xscale("log")
        #Bins holding only vanishingly small triplet weights would otherwise stretch the log axis by tens of decades
        if peaks[name] > 0: ax.set_ylim(bottom=peaks[name]*1e-6)
        fig.savefig(os.path.join(out_dir,name+".png"))
        fig.savefig(os.path.join(out_dir,name+".pdf"))
        plt.close(fig)
        print(f"Plotting E3C to {out_dir}/{name}.pdf")

    return

def highlevel_plot(plot_inputs, results=None, labels=["original","generated","predicted"], out_dir="./Plots/",):
    '''
    Plot with the consitient multiplicity, jet-pt, jet-mass, DR(const, j), and etc
    '''

    linestyles=["-","--","-.",":"]
    Nplots=12
    Ncols=6
    Nrows = int(np.ceil(Nplots/Ncols))

    fig = plt.figure(figsize=(4.0*Ncols, 5.0*Nrows))
    subfigs = fig.subfigures(Nrows, Ncols).ravel()
    outer = fig.add_gridspec(Nrows, Ncols)
    axs_list, rax_list = [], []
    for ip in range(Nplots):
        inner = outer[ip // Ncols, ip % Ncols].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.0) #subgridspec splits the "outer" plot into 2
        axs_list.append(fig.add_subplot(inner[0])) #create main plot
        rax_list.append(fig.add_subplot(inner[1], sharex=axs_list[-1])) #creates ratio plot with shared axis

    '''   
    fig = plt.figure(figsize=(4.0*Ncols, 5.0*Nrows), layout="constrained")
    subfigs = fig.subfigures(Nrows, Ncols).ravel()
    axs_list, rax_list = [], []
    for sf in subfigs[:Nplots]:
        ax, rax = sf.subplots(2, 1, sharex=True, height_ratios=[3, 1], gridspec_kw={"hspace": 0.0})
        axs_list.append(ax)
        rax_list.append(rax)
    '''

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
    names = ["jet_pt", "jet_mass", "jet_eta", "const_dphi", "const_deta", "const_dR", "multiplicity", "tau21", "tau32", "d2", "msd", "log_m2_pt2"]
    metrics = {}
    for ip, xlabel in zip(range(0,Nplots), [r"$p_{T}$", r"$m$",r"$\eta$",r"$\Delta\phi$",r"$\Delta\eta$",r"$\Delta R(Constituent, jet-axis)$","Multiplicity",r"$\tau_{21}$", r"$\tau_{32}$", r"$D_2^{(\beta=1)}$", r"$m_{SD}$", r"$log(m^2/p_{T}^2)$"]):
        #Integer multiplicity gets one bin per value, equal-width bins would alternately catch one and two values
        bins = np.arange(mins[ip]-0.5, maxs[ip]+1.5) if xlabel=="Multiplicity" else 20
        counts, _ = hist_with_ratio(axs_list[ip], rax_list[ip], plots[ip], labels, linestyles, (mins[ip], maxs[ip]), xlabel, bins=bins)
        metrics[names[ip]] = hist_metrics(counts[0], counts[1])

    #Save the metrics of each observable, dict over observables of dicts {chi2_dof, JSD, hellinger, TV, ...}
    for key, m in metrics.items(): print(f"highlevel {key}", " ".join(f"{k} {v:.4g}" for k, v in m.items()))
    if results is not None: results["highlevel_metrics"]=metrics

    name = "highlevel"
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir,name+".png"))
    fig.savefig(os.path.join(out_dir,name+".pdf"))
    plt.close(fig)
    print(f"Plotting high-level observables to {out_dir}/{name}.pdf")

    return

def lund_graph_plot(graphs, labels=["original","generated","predicted"], out_dir="./Plots/", name="lund_graph", Nexamples=4, seed=0):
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
    max_depth = max([int(gs[ii]["depth"].max()) for gs in graphs for ii in examples if len(gs[ii]["depth"])] + [1])
    norm = mcolors.Normalize(vmin=0, vmax=max_depth)
    cmap = plt.get_cmap("viridis")

    fig, axs = plt.subplots(Nin, len(examples), figsize=(4.0*len(examples)+1.5, 3.6*Nin), squeeze=False, sharex=True, sharey=True, constrained_layout=True)
    for jj, gs in enumerate(graphs):
        for kk, index in enumerate(examples):
            ax = axs[jj, kk]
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
            if len(x): ax.scatter(x[:1], y[:1], marker="*", s=180, color="C3", edgecolors="black", linewidths=0.5, zorder=5)

            ax.set_title(f"{str(labels[jj]).splitlines()[0]}: jet {index}, {len(x)} splits", fontsize=9)
            ax.set_xlabel(r"$\log(1/\Delta R)$")
            ax.set_ylabel(r"$\log(k_t)$")

    #Legend and depth colour bar
    handles = [plt.Line2D([], [], marker="*", color="C3", markeredgecolor="black", linestyle="", markersize=12, label="first split"),
               plt.Line2D([], [], marker="o", color="grey", markeredgecolor="black", linestyle="-", lw=1.5, label="primary")]
    if full: handles.append(plt.Line2D([], [], marker="o", color="grey", linestyle="-", lw=0.8, markersize=4, label="secondary"))
    axs[0, 0].legend(handles=handles, fontsize=8, loc="lower left")
    axs[0, 0].set_xlim(lims[0, 1] - margin[1], lims[1, 1] + margin[1])
    axs[0, 0].set_ylim(lims[0, 0] - margin[0], lims[1, 0] + margin[0])
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, fraction=0.02, pad=0.01)
    cbar.set_label("Depth in tree" if full else "Primary emission index")
    fig.suptitle("Lund Tree Graphs" if full else "Primary Lund Plane Graphs (no full tree in ktdr)", fontsize=14)

    fig.savefig(os.path.join(out_dir,name+".png"))
    fig.savefig(os.path.join(out_dir,name+".pdf"))
    plt.close(fig)
    print(f"Plotting Lund graphs to {out_dir}/{name}.pdf")

def lund_graph_tree_plot(graphs, labels=["original","generated","predicted"], out_dir="./Plots/", name="lund_graph_tree", Nexamples=2, seed=0):
    '''
    Representative Lund graphs drawn as trees (force-directed layout, see _tree_layout), in the style of the ATLAS LundNet
    graph figures: each split is a node connected to its parent split, the primary Lund plane is the red chain with arrows
    from the first split. The columns colour the same nodes by delta_R, z and log10(kt), with fixed colour ranges shared by
    all rows. The rows are the samples for each of the Nexamples jets (the same jets as lund_graph_plot for the same seed).
    z is unknown (grey) for ktdr graphs.
    '''
    examples = _representative_jets(graphs, Nexamples, seed)
    features = [(r"$\Delta R$", lambda g: np.exp(-g["points"][:, 1]), (0.0, 1.0)),
                (r"$z$", lambda g: g["z"], (0.0, 0.5)),
                (r"$\log_{10}(k_T)$", lambda g: g["points"][:, 0] / np.log(10), (-3.0, 2.0))]
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="lightgrey")

    Nrows = len(examples) * len(graphs)
    fig, axs = plt.subplots(Nrows, len(features), figsize=(5.0*len(features), 4.2*Nrows + 0.8), squeeze=False, constrained_layout=True)
    for kk, index in enumerate(examples):
        for jj, gs in enumerate(graphs):
            row = kk*len(graphs) + jj
            g = gs[index]
            pos = _tree_layout(g["parent"])
            for col, (label, values, vrange) in enumerate(features):
                ax = axs[row, col]

                #Edges child -> parent split, the primary chain in red with arrows away from the first split
                for child in np.flatnonzero(g["parent"] >= 0):
                    parent = g["parent"][child]
                    if g["primary"][child]:
                        ax.annotate("", xy=pos[child], xytext=pos[parent], arrowprops=dict(arrowstyle="-|>", color="red", lw=2.0, shrinkA=4, shrinkB=4), zorder=2)
                    else:
                        ax.plot(pos[[parent, child], 0], pos[[parent, child], 1], color="black", lw=1.0, zorder=1)

                #Nodes coloured by the feature
                ax.scatter(pos[:, 0], pos[:, 1], c=np.ma.masked_invalid(values(g)), cmap=cmap, norm=mcolors.Normalize(*vrange), s=90, edgecolors="white", linewidths=0.6, zorder=3, plotnonfinite=True)
                ax.set_aspect("equal", adjustable="datalim")
                ax.axis("off")
            axs[row, 1].set_title(f"{str(labels[jj]).splitlines()[0]}: jet {index}, {len(g['parent'])} splits", fontsize=11)

    #Legend and one horizontal colour bar per feature
    axs[0, 0].legend(handles=[plt.Line2D([], [], color="red", lw=2.0, label="Primary LJP")], loc="upper left", fontsize=10)
    for col, (label, _, vrange) in enumerate(features):
        cbar = fig.colorbar(plt.cm.ScalarMappable(norm=mcolors.Normalize(*vrange), cmap=cmap), ax=axs[:, col], orientation="horizontal", fraction=0.03, pad=0.02)
        cbar.set_label(label, fontsize=14)

    fig.savefig(os.path.join(out_dir,name+".png"))
    fig.savefig(os.path.join(out_dir,name+".pdf"))
    plt.close(fig)
    print(f"Plotting Lund tree graphs to {out_dir}/{name}.pdf")

def lund_topology_plot(graphs, results=None, labels=["original","generated","predicted"], out_dir="./Plots/", name="lund_topology"):
    '''
    Topology of the Lund graphs (see helpers_lundtree.graph_topology) with ratios to the original, stores
    results["lundgraph_metrics"] and results["lundgraph_frac_wider_child"] for the first generated sample.
    Observables that need the full tree are skipped for primary-only (ktdr) graphs.
    '''
    linestyles=["-","--","-.",":"]
    xlabels = {
        "n_splits": "Number of splits", "n_primary": "Number of primary splits", "n_secondary_planes": "Number of secondary planes",
        "max_depth": "Maximum split depth", "mean_leaf_depth": "Mean leaf depth", "primary_fraction": "Primary fraction of splits",
        "split_depth": "Split depth", "edge_dlog_inv_dR": r"Edge $\Delta\log(1/\Delta R)$ (child - parent)", "edge_dlog_kt": r"Edge $\Delta\log(k_t)$ (child - parent)",
    }
    integer = ["n_splits", "n_primary", "n_secondary_planes", "max_depth", "split_depth"]

    #Per sample arrays of each observable, per jet for scalars and concatenated for per-split/per-edge arrays
    topologies = [[helpers_lundtree.graph_topology(g) for g in gs] for gs in graphs]
    plots = {}
    for key in xlabels:
        arrays = [np.concatenate([np.atleast_1d(t[key]) for t in ts] + [np.zeros(0)]).astype(float) for ts in topologies]
        arrays = [a[np.isfinite(a)] for a in arrays]
        if all(len(a) > 0 for a in arrays): plots[key] = arrays

    Nplots=len(plots)
    Ncols=min(Nplots, 5)
    Nrows=int(np.ceil(Nplots/Ncols))
    fig = plt.figure(figsize=(4.0*Ncols, 5.0*Nrows))
    outer = fig.add_gridspec(Nrows, Ncols)
    metrics = {}
    for ip, (key, arrays) in enumerate(plots.items()):
        inner = outer[ip // Ncols, ip % Ncols].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.0)
        ax = fig.add_subplot(inner[0])
        rax = fig.add_subplot(inner[1], sharex=ax)
        lo, hi = min(np.min(a) for a in arrays), max(np.max(a) for a in arrays)
        bins = np.arange(lo-0.5, hi+1.5) if key in integer else 20
        counts, _ = hist_with_ratio(ax, rax, arrays, labels, linestyles, (lo, hi), xlabels[key], bins=bins)
        metrics[key] = hist_metrics(counts[0], counts[1])

    #Children wider than their parent split
    frac_wider = [float(np.mean(a < 0)) for a in plots["edge_dlog_inv_dR"]] if "edge_dlog_inv_dR" in plots else []
    for label, frac in zip(labels, frac_wider): print(f"{str(label).splitlines()[0]}: fraction of Lund-graph children wider than their parent {frac:.4f}")

    #Save the metrics of each observable, dict over observables of dicts {chi2_dof, JSD, hellinger, TV, ...}
    for key, m in metrics.items(): print(f"lundgraph {key}", " ".join(f"{k} {v:.4g}" for k, v in m.items()))
    if results is not None:
        results["lundgraph_metrics"]=metrics
        if len(frac_wider) > 1: results["lundgraph_frac_wider_child"]=frac_wider[1]

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir,name+".png"))
    fig.savefig(os.path.join(out_dir,name+".pdf"))
    plt.close(fig)
    print(f"Plotting Lund-graph topology to {out_dir}/{name}.pdf")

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

      max_events = min( args.validation_size, len(test_loader.dataset))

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
      starttime=time.time()
      write_idx = 0
      Nimages = 0
      for batch, X in enumerate(test_loader):
        #input data
        X, mask, jet=helpers.format_input(X, **helpers.format_input_args(args))

        batch_size = X.shape[0]
        Nimages+=X.shape[0]
        if write_idx >= max_events:
            break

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

          #Generate the image
          try:
              generated_seq = model.generate(out_dimensions=X.shape, c=jet) if args.conditional else model.generate(out_dimensions=X.shape)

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
            starttime_single=time.time()
            print(generated[imodel][0])
            single_image_time=(time.time()-starttime_single)*1000
            print("Took %.2e ms to generate 1 image"%(single_image_time), flush=True)
            printed_example = True
            if results: results["single_image_time"]=single_image_time

          #save some memory quicker between CUDA/pytorch
          del generated_seq
        del original_seq
        del X
        write_idx = end_idx

      full_image_time=(time.time()-starttime)/60
      print("Took %.2f min to generate %i images"%(full_image_time,Nimages), flush=True) 
      if results: results["full_image_time"]=full_image_time
      if results: results["validate_N"]=Nimages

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

def plot_validation_samples(args, original, generated, jet_list, labels, unavailable_reasons, results=None, overwrite_metadata=False):
  """Make all validation plots from the original and generated samples, see validate_unbinned_models."""
  with torch.inference_mode():
    active_labels = [labels[0]]
    active_labels.extend( labels[imodel + 1] for imodel, g in enumerate(generated) if g is not None and imodel + 1 < len(labels))
    unavailable_notes = [ ( labels[imodel + 1] if imodel + 1 < len(labels) else f"generated_{imodel}", reason,) for imodel, reason in enumerate(unavailable_reasons) if reason is not None ]

    #Save some dim info
    Njet=original.shape[0]
    Nconst=original.shape[1]

    if overwrite_metadata and results is None: results={}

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
        feature_labels=[f"{label} (preprocessed)" for label in PROJECTION_LABELS.get(args.input_format, [])],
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

      #The jet direction and pT come from the conditioning jet
      root_kinematics = jet_list.numpy().astype(np.float64)[:, :3]

      #Reconstruct the constituent 4-vectors for the jet-level plots
      summaries = [helpers_lundtree.summarize_trees(p, root_kinematics) for p in plot_inputs]
      for summary, label in zip(summaries, labels):
        print(f"{label}: {summary['failed']}/{len(summary['tokens'])} trees could not be reconstructed", flush=True)
        if results and label != labels[0]: results["frac_unreconstructed"] = summary["failed"]/len(summary["tokens"])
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

      original_np=helpers.make_absolute_constituents(original_np,jet_list.numpy())
      generated_np = [helpers.make_absolute_constituents(g,jet_list.numpy()) for g in generated_np]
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
        title="Primary Lund Plane Distribution",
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
        title="Primary Lund Plane Fractional Difference",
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
          title="Full Lund Plane Distribution",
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
        title="Full Lund Plane Fractional Difference",
    )

    #Representative Lund-tree graphs and their topology
    lund_graph_plot(lund_graphs, labels=active_labels, out_dir=args.plot_dir, seed=args.seed)
    lund_graph_tree_plot(lund_graphs, labels=active_labels, out_dir=args.plot_dir, seed=args.seed)
    lund_topology_plot(lund_graphs, results, labels=active_labels, out_dir=args.plot_dir)

    if overwrite_metadata:
        helpers.update_result_metadata(args, results)
