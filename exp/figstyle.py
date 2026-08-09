"""Figure typography sized for how the figures actually appear in the paper.

main.tex is elsarticle preprint/12pt, whose \\textwidth is 390pt = 5.40in.  A
figure drawn 16.5in wide and included at \\textwidth is therefore scaled by
0.33, so a nominally 13pt label prints at 4.3pt.  That is why every figure read
as unlabelled.

`paper_rc(width_in)` inverts that: given the figure's width in inches it sets
font sizes so the *printed* size is `target_pt`, and scales line widths and
markers by the same factor so nothing else shrinks away.  Keep figures at most
about twice \\textwidth -- past that the required font sizes start crowding out
the data.
"""

import matplotlib.pyplot as plt

TEXTWIDTH_IN = 390.0 / 72.27          # elsarticle preprint,12pt


def paper_rc(width_in, target_pt=8.0, frac=1.0):
    """Set rcParams for a figure `width_in` inches wide included at
    `frac` * \\textwidth.  Returns the font scale factor actually used."""
    scale = (frac * TEXTWIDTH_IN) / float(width_in)
    f = target_pt / scale
    plt.rcParams.update({
        "font.size": f,
        "axes.titlesize": f * 1.05,
        "axes.labelsize": f * 1.05,
        "xtick.labelsize": f * 0.92,
        "ytick.labelsize": f * 0.92,
        "legend.fontsize": f * 0.74,
        "legend.title_fontsize": f * 0.92,
        "lines.linewidth": 0.135 * f,
        "lines.markersize": 0.30 * f,
        "axes.linewidth": 0.055 * f,
        "xtick.major.width": 0.055 * f,
        "ytick.major.width": 0.055 * f,
        "xtick.major.size": 0.28 * f,
        "ytick.major.size": 0.28 * f,
        "xtick.minor.width": 0.04 * f,
        "ytick.minor.width": 0.04 * f,
        "grid.linewidth": 0.045 * f,
        "legend.frameon": True,
        "legend.framealpha": 0.85,
        "legend.borderpad": 0.3,
        "legend.labelspacing": 0.3,
        "legend.handlelength": 1.6,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })
    return f
