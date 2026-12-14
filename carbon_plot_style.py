"""Shared styling for the carbon-fiber figures."""
import matplotlib.pyplot as plt

COLORS = {
    "AD": "#2563eb",
    "Weibull": "#d97706",
    "FAB": "#0d9488"
}

LINESTYLES = {
    "AD": "-",
    "Weibull": "--",
    "FAB": "-."
}



def set_carbon_style():
    """Use the report figure style without relying on notebook state."""
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42
    })
