import os
import re
import math
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.transforms import Bbox

'''
Common style of every figure, everything that sets the look is here:
  - LABELS holds the text of every axis, legend and title, edit it there
  - every plot is a grid of pads of the same size PAD, saved as one figure and as one file per pad in out_dir/PANEL_DIR
'''

# ---------------------------------------------------------------------
# Sizes [inches], fonts and colours
# ---------------------------------------------------------------------
PAD = (3.4, 3.0)  #one journal column. Figures are at most 3 pads wide by default, so the text stays ~7pt when scaled down to a 7 inch page
MARGINS = {"left": 0.68, "right": 0.12, "bottom": 0.48, "top": 0.26}  #from the edge of a pad to its axis frame
CBAR_WIDTH = 0.72  #taken from the axis frame by a colour bar and its labels
FORMATS = ("png", "pdf")
PANEL_DIR = "panels"

#The first entry is the target (black solid), then one colour-blind safe colour and one line style per model
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (8, 2))]
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10, "legend.title_fontsize": 10,
    "axes.prop_cycle": plt.cycler(color=["black", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8C6D00", "#56B4E9", "#7F3C8D"]),
    "axes.titlelocation": "left", "axes.titley": 1.0, "axes.titlepad": 5, "axes.labelpad": 3, "axes.linewidth": 0.8, "lines.linewidth": 1.3, "lines.markersize": 3,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True,
    "axes.formatter.limits": (-2, 4), "axes.formatter.use_mathtext": True,
    "legend.frameon": False, "legend.handlelength": 1.7, "legend.handletextpad": 0.5, "legend.labelspacing": 0.25, "legend.columnspacing": 0.8, "legend.borderaxespad": 0.3,
    "savefig.dpi": 300, "pdf.fonttype": 42,
})

# ---------------------------------------------------------------------
# Labels, by the name used in the code. Names which are not listed are drawn as they are
# ---------------------------------------------------------------------
LABELS = {
    #samples
    "original": "Target", "target": "Target", "generated": "Generated",
    #constituents
    "E": r"$E$ [GeV]", "px": r"$p_x$ [GeV]", "py": r"$p_y$ [GeV]", "pz": r"$p_z$ [GeV]",
    "ptfrac": r"$p_\mathrm{T}/p_\mathrm{T}^\mathrm{jet}$", "deta": r"$\Delta\eta$", "dphi": r"$\Delta\phi$",
    #jets
    "jet_pt": r"$p_\mathrm{T}^\mathrm{jet}$ [GeV]", "jet_mass": r"$m^\mathrm{jet}$ [GeV]", "jet_eta": r"$\eta^\mathrm{jet}$",
    "const_dphi": r"$\Delta\phi$(constituent, jet)", "const_deta": r"$\Delta\eta$(constituent, jet)", "const_dR": r"$\Delta R$(constituent, jet)",
    "multiplicity": "Constituent multiplicity", "tau21": r"$\tau_{21}$", "tau32": r"$\tau_{32}$", "d2": r"$D_2^{(\beta=1)}$",
    "msd": r"$m_\mathrm{SD}$ [GeV]", "log_m2_pt2": r"$\ln(m^2/p_\mathrm{T}^2)$",
    #energy correlators
    "R": r"$R$", "R_L": r"$R_\mathrm{L}$", "EEC": r"EEC($R$)", "E3C": r"E3C($R_\mathrm{L}$)",
    #Lund plane and trees
    "log_kt": r"$\ln(k_\mathrm{t}/\mathrm{GeV})$", "log_inv_delta_R": r"$\ln(1/\Delta R)$", "log_z": r"$\ln(z)$", "varphi": r"$\varphi$",
    "dR": r"$\Delta R$", "z": r"$z$", "log10_kt": r"$\log_{10}(k_\mathrm{t}/\mathrm{GeV})$", "split": "Node type",
    "lund_primary": "Primary Lund plane", "lund_full": "Full Lund plane",
    "lund_density": r"$N_\mathrm{splits}\,/\,N_\mathrm{jets}$", "lund_ratio": r"$1-N_\mathrm{gen}/N_\mathrm{target}$", "lund_outside": r"$N_\mathrm{gen}/N_\mathrm{jets}$", "outside": "Outside target",
    "n_splits": "Number of splits", "n_primary": "Number of primary splits", "n_secondary_planes": "Number of secondary planes",
    "max_depth": "Maximum split depth", "mean_leaf_depth": "Mean leaf depth", "primary_fraction": "Primary fraction of splits", "split_depth": "Split depth",
    "edge_dlog_inv_dR": r"$\Delta\ln(1/\Delta R)$ (child $-$ parent)", "edge_dlog_kt": r"$\Delta\ln(k_\mathrm{t})$ (child $-$ parent)",
    "depth": "Depth in tree", "depth_primary": "Primary split index", "first_split": "First split", "primary": "Primary", "secondary": "Secondary",
    #common axes
    "counts": "Counts", "ratio": "Ratio", "density": "Density per split", "fraction": "Fraction of tokens",
    #training and scaling
    "epoch": "Epoch", "loss": "Loss", "delta_loss": r"Loss $-$ minimum $+$ 1", "lr": "Learning rate", "bce": "BCE loss", "score": "Classifier score",
    "fpr": "False positive rate", "tpr": "True positive rate",
    "train_N": "Training jets", "model_paramaters": "Model parameters", "flop_history": "Training compute [FLOP]", "train_losses": "Training loss", "best_loss": "Best test loss",
    "EEC_JSD": "EEC JSD", "E3C_JSD": "E3C JSD", "lund_primary_ratio_JSD": "Primary Lund plane JSD", "lund_full_ratio_JSD": "Full Lund plane JSD",
    "lund_primary_ratio_frac_outside": "Primary splits outside target", "lund_full_ratio_frac_outside": "Splits outside target",
    "highlevel_metrics_multiplicity_JSD": "Multiplicity JSD", "highlevel_metrics_log_m2_pt2_JSD": r"$\ln(m^2/p_\mathrm{T}^2)$ JSD",
    "highlevel_metrics_jet_pt_JSD": r"$p_\mathrm{T}^\mathrm{jet}$ JSD", "highlevel_metrics_tau21_JSD": r"$\tau_{21}$ JSD",
    "projection_lund_primary_c2st_AUC": "Primary Lund plane C2ST AUC", "projection_lund_full_c2st_AUC": "Full Lund plane C2ST AUC", "projection_4vec_c2st_AUC": "Four-vector C2ST AUC",
}

def get_label(name):
    return LABELS.get(name, str(name))

def safe_name(name):
    '''Text as a part of a file name'''
    return re.sub(r"[^\w.-]+", "_", str(name)).strip("_")

# ---------------------------------------------------------------------
# Make and save the pads
# ---------------------------------------------------------------------
def make_pads(n, ncols=None, ratio=False, cbar=0):
    '''
    Figure with n pads of size PAD, in rows of ncols. Returns the figure, the [n] main axes and the [n] extra axes of each pad:
    the ratio panel underneath, or the list of cbar colour bar axes stacked on the right.
    '''
    ncols = ncols or (2 if n==4 else min(n, 3))
    nrows = math.ceil(n/ncols)
    fig = plt.figure(figsize=(ncols*PAD[0], nrows*PAD[1]))
    add_axes = lambda x, y, w, h, **kw: fig.add_axes([x/fig.get_figwidth(), y/fig.get_figheight(), w/fig.get_figwidth(), h/fig.get_figheight()], **kw)
    width = PAD[0] - MARGINS["left"] - MARGINS["right"] - (CBAR_WIDTH if cbar else 0)
    height = PAD[1] - MARGINS["bottom"] - MARGINS["top"]
    split = 0.3*height if ratio else 0

    axs, extra_axs = [], []
    for ip in range(n):
        x, y = (ip % ncols)*PAD[0] + MARGINS["left"], (nrows - 1 - ip//ncols)*PAD[1] + MARGINS["bottom"]
        axs.append(add_axes(x, y + split, width, height - split))
        if ratio: extra_axs.append(add_axes(x, y, width, split, sharex=axs[-1]))
        if cbar: extra_axs.append([add_axes(x + width + 0.07, y + ic*(height + 0.2)/cbar, 0.1, (height + 0.2)/cbar - 0.2) for ic in range(cbar)])
    return fig, axs, extra_axs

class PlainLogFormatter(ticker.LogFormatterSciNotation):
    '''0.2 instead of 2 x 10^-1, for log axes over about a decade'''
    def __call__(self, x, pos=None):
        return f"{x:g}" if super().__call__(x, pos) else ""

def add_legend(ax, loc=None, title=None):
    '''Legend of the labelled artists of ax. Without a loc it goes on top and the y range grows, so it never covers the data'''
    handles, labels = ax.get_legend_handles_labels()
    if len(labels)==0 or ax.get_legend() is not None: return
    handles = [plt.Line2D([], [], color=h.get_edgecolor(), linestyle=h.get_linestyle()) if isinstance(h, plt.Polygon) else h for h in handles] #histograms as lines, not boxes
    options = dict(loc=loc or "upper right", title=title, ncols=1 if len(labels)<=3 else 2)
    legend = ax.legend(handles, labels, **options)
    width = legend.get_window_extent().width/ax.get_window_extent().width + 0.04
    if width > 1: legend = ax.legend(handles, labels, fontsize=plt.rcParams["legend.fontsize"]/width, **options) #shrink it to fit in the pad
    if loc is None:
        fraction = legend.get_window_extent().height/ax.get_window_extent().height + 0.06
        low, high = ax.transScale.transform([(1, y) for y in ax.get_ylim()])[:, 1]
        ax.set_ylim(top=ax.transScale.inverted().transform((1, low + (high - low)/(1 - fraction)))[1])

def save_fig(fig, out_dir, name, panels=None, loc=None):
    '''
    Save out_dir/name, and if given the names of its panels also every pad on its own as out_dir/PANEL_DIR/name_panel, all with the size PAD.
    The full figure only repeats a legend (see add_legend) when its entries change, the single pads always have one.
    '''
    os.makedirs(os.path.join(out_dir, PANEL_DIR) if panels else out_dir, exist_ok=True)

    #All axes of each pad, from the cell of the grid they are in
    pads = {}
    for ax in fig.axes:
        pads.setdefault(tuple(ax.get_position().min*fig.get_size_inches()//PAD), []).append(ax)
        #Vector colour bars, matplotlib rasterizes each one in the pdf on a canvas of the whole figure which takes GBs
        for artist in ax.collections:
            if artist.get_rasterized(): artist.set(rasterized=False, edgecolor="face")

    entries = [axs[0].get_legend_handles_labels()[1] for axs in pads.values()]
    for ip, axs in enumerate(pads.values()):
        if entries[ip] not in entries[:ip]: add_legend(axs[0], loc)
        low, high = axs[0].get_ylim()
        if axs[0].get_yscale()=="log" and low >= 1e-3 and high < min(20*low, 1e4):
            axs[0].yaxis.set_major_formatter(PlainLogFormatter())
            axs[0].yaxis.set_minor_formatter(PlainLogFormatter())
    for ext in FORMATS: fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))

    for text in fig.texts: text.set_visible(False)
    for panel, ((col, row), axs) in zip(panels or [], pads.items()):
        add_legend(axs[0], loc)
        for ax in fig.axes: ax.set_visible(ax in axs)
        for ext in FORMATS: fig.savefig(os.path.join(out_dir, PANEL_DIR, f"{name}_{safe_name(panel)}.{ext}"), bbox_inches=Bbox.from_bounds(col*PAD[0], row*PAD[1], *PAD))
    plt.close(fig)
    print(f"Plotting {name} to {out_dir}/{name}.pdf", flush=True)
