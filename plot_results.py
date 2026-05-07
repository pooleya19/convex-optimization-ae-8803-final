import os
import numpy as np
import matplotlib.pyplot as plt


# IEEE-ish defaults: serif fonts, modest line widths, decent DPI for PDF.
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "lines.linewidth": 1.3,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def export_figure(fig, figure_path):
    for ext in ("pdf", "png"):
        figure_full_path = figure_path + "." + ext
        fig.savefig(figure_full_path)
        print("Exported figure to %s." % figure_full_path)


def plot_data_band(ax, x, mat, label, color, log_y=False):
    mean = np.nanmean(mat, axis=1)
    std = np.nanstd(mat, axis=1)
    if log_y:
        # If log scale, avoid going negative
        low = np.maximum(mean - std, mean * 1e-3)
        high = mean + std
    else:
        low, high = mean - std, mean + std
    ax.plot(x, mean, color=color, label=label, marker="o", markersize=3)
    ax.fill_between(x, low, high, color=color, alpha=0.2)


# Plot experiment 1: eigenvalue ratios and accuracy vs noise
def plot_experiment_1(data_folder_path:str, plots_folder_path:str, save_figs:bool):
    path = os.path.join(data_folder_path, "exp1_tightness_vs_noise.npz")
    data = np.load(path)
    sigmas = data["sigmas"]
    eig = data["eig_top4"]   # (S, T, 4)

    eigenvalue_ratio = eig[:, :, 3] / eig[:, :, 2]   # lambda 4 / lambda 3

    fig, axes = plt.subplots(1, 4, figsize=(10, 3.2))
    # fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))

    # Plot eigenvalue ratios
    ax = axes[0]
    plot_data_band(ax, sigmas, eigenvalue_ratio, r"$\lambda_4/\lambda_3$", "C0", log_y=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Noise Level $\sigma$ (rad)")
    ax.set_ylabel(r"$\lambda_4 / \lambda_3$")
    # ax.set_title("SDP Eigenvalue Ratio")
    ax.legend()

    # Plot objective function (true) values
    ax = axes[1]
    plot_data_band(ax, sigmas, data["obj_func_true_true"], "True", "C2")
    plot_data_band(ax, sigmas, data["obj_func_true_convex"], "Convex", "C0")
    plot_data_band(ax, sigmas, data["obj_func_true_riemannian"], "Riemannian", "C3")
    ax.set_xscale("log")
    ax.set_xlabel(r"Noise Level $\sigma$ (rad)")
    ax.set_ylabel("(True) Objective Function Value")
    # title = "(True) Objective Value vs. Noise"
    # ax.set_title(title)
    ax.legend()

    # Plot objective function (noisy) values
    ax = axes[2]
    plot_data_band(ax, sigmas, data["obj_func_noisy_true"], "True", "C2")
    plot_data_band(ax, sigmas, data["obj_func_noisy_convex"], "Convex", "C0")
    plot_data_band(ax, sigmas, data["obj_func_noisy_riemannian"], "Riemannian", "C3")
    ax.set_xscale("log")
    ax.set_xlabel(r"Noise Level $\sigma$ (rad)")
    ax.set_ylabel("(Noisy) Objective Function Value")
    # ax.set_ylabel("Objective Function Value")
    # title = "(Noisy) Objective Value vs. Noise"
    # ax.set_title(title)
    ax.legend()

    # Plot error values
    ax = axes[3]
    plot_data_band(ax, sigmas, data["error_convex"], "Convex", "C0")
    plot_data_band(ax, sigmas, data["error_riemannian"], "Riemannian", "C3")
    ax.set_xscale("log")
    ax.set_xlabel(r"Noise Level $\sigma$ (rad)")
    ax.set_ylabel("Vertex Error Value")
    # title = "Vertex Error Value vs. Noise"
    # ax.set_title(title)
    ax.legend()

    # Save figure
    fig.tight_layout()
    if save_figs:
        figure_path = os.path.join(plots_folder_path, "exp1_tightness_vs_noise")
        export_figure(fig, figure_path)


# Plot experiment 2: runtime + accuracy vs n
def plot_experiment_2(data_folder_path:str, plots_folder_path:str, save_figs:bool):
    path = os.path.join(data_folder_path, "exp2_runtime_vs_n.npz")
    data = np.load(path)
    ns = data["ns"]

    fig, axes = plt.subplots(1, 4, figsize=(10, 3.2))
    # fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))

    # Plot runtime
    ax = axes[0]
    plot_data_band(ax, ns, data["time_convex"], "Convex", "C0", log_y=True)
    plot_data_band(ax, ns, data["time_riemannian"], "Riemannian", "C3", log_y=True)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of Nodes $n$")
    ax.set_ylabel("Computation Time (s)")
    ax.legend()

    # Plot objective function (true) values
    ax = axes[1]
    plot_data_band(ax, ns, data["obj_func_true_true"], "True", "C2")
    plot_data_band(ax, ns, data["obj_func_true_convex"], "Convex", "C0")
    plot_data_band(ax, ns, data["obj_func_true_riemannian"], "Riemannian", "C3")
    ax.set_xscale("log")
    ax.set_xlabel("Number of Nodes $n$")
    ax.set_ylabel("(True) Objective Function Value")
    # ax.set_title("(True) Objective Value vs. Number of Nodes")
    ax.legend()

    # Plot objective function (noisy) values
    ax = axes[2]
    plot_data_band(ax, ns, data["obj_func_noisy_true"], "True", "C2")
    plot_data_band(ax, ns, data["obj_func_noisy_convex"], "Convex", "C0")
    plot_data_band(ax, ns, data["obj_func_noisy_riemannian"], "Riemannian", "C3")
    ax.set_xscale("log")
    ax.set_xlabel("Number of Nodes $n$")
    ax.set_ylabel("(Noisy) Objective Function Value")
    # ax.set_ylabel("Objective Function Value")
    # ax.set_title("(Noisy) Objective Value vs. Number of Nodes")
    ax.legend()

    # Plot error values
    ax = axes[3]
    plot_data_band(ax, ns, data["error_convex"], "Convex", "C0")
    plot_data_band(ax, ns, data["error_riemannian"], "Riemannian", "C3")
    ax.set_xscale("log")
    ax.set_xlabel("Number of Nodes $n$")
    ax.set_ylabel("Vertex Error Value")
    # title = "Vertex Error Value vs. Number of Nodes"
    # ax.set_title(title)
    ax.legend()

    # Save figure
    fig.tight_layout()
    if save_figs:
        figure_path = os.path.join(plots_folder_path, "exp2_runtime_vs_n")
        export_figure(fig, figure_path)


# Plot experiment 3: objective function vs iteration
def plot_experiment_3(data_folder_path:str, plots_folder_path:str, save_figs:bool):
    path = os.path.join(data_folder_path, "exp3_convergence_curves.npz")
    data = np.load(path)
    cost = data["cost_matrix"]   # (num_inits, max_iters), NaN-padded
    obj_func_noisy_convex = data["obj_func_noisy_convex"]
    obj_func_noisy_true = data["obj_func_noisy_true"]

    fig, ax = plt.subplots(figsize=(5.5, 3.6))

    # The pymanopt cost is the SDP dual-style objective (-2 sum tr ...), shifted
    # away from the Frobenius objective by an additive constant. To put it on
    # the same axis as obj_sdp_rounded, we plot (cost - cost_min + obj_sdp_min)
    # — but simpler: plot (cost - cost.min()) on log axis to show convergence
    # rate, and overlay obj_sdp_rounded on a twin? Cleaner: just plot raw cost
    # and overlay obj_sdp via a converted reference.
    #
    # The Frobenius objective equals (cost + 2 * num_edges * 3) modulo a
    # constant tied to the trace identity. We don't know num_edges here —
    # plotting the raw pymanopt cost is fine and the SDP overlay is dropped.

    iters = np.arange(cost.shape[1])
    for k in range(cost.shape[0]):
        if k==0:
            ax.plot(iters, cost[k], color="C3", alpha=0.4, linewidth=1.0, label="Riemannian")
        else:
            ax.plot(iters, cost[k], color="C3", alpha=0.4, linewidth=1.0)
    
    ax.plot(iters, obj_func_noisy_convex * np.ones(shape=len(iters)), color="C0", linewidth=1.0, label="Convex")
    ax.plot(iters, obj_func_noisy_true * np.ones(shape=len(iters)), color="C2", linewidth=1.0, label="True")

    ax.set_xlabel("Iteration Count")
    ax.set_ylabel("Objective Function Value")
    # ax.set_title(
    #     f"Convergence over {cost.shape[0]} random inits "
    #     f"(n={int(data['n'])}, $\\sigma$={float(data['sigma']):.2g})"
    # )
    ax.set_yscale("log")
    ax.legend()

    # Save figure
    fig.tight_layout()
    if save_figs:
        figure_path = os.path.join(plots_folder_path, "exp3_convergence_curves")
        export_figure(fig, figure_path)


# Run experiment 4: initialization sensitivity
def plot_experiment_4(data_folder_path:str, plots_folder_path:str, save_figs:bool):
    path = os.path.join(data_folder_path, "exp4_init_sensitivity.npz")
    data = np.load(path)
    obj_func_noisy_riemannian_random = data["obj_func_noisy_riemannian_random"]
    obj_func_noisy_riemannian_tree = data["obj_func_noisy_riemannian_tree"]
    obj_func_noisy_convex = data["obj_func_noisy_convex"]

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.hist(obj_func_noisy_riemannian_random, bins=20, color="C3", alpha=0.7, edgecolor="black", label="Random")
    ax.axvline(obj_func_noisy_convex, color="C0", linestyle="--", linewidth=1.5, label="Convex")
    ax.axvline(obj_func_noisy_riemannian_tree, color="C2", linestyle=":", linewidth=1.5, label="Spanning Tree")
    ax.set_xlabel("Objective Function Value")
    ax.set_ylabel("Histogram Count")
    # ax.set_title(
    #     f"Riemannian final objective over {len(final_objs)} random inits "
    #     f"(n={int(data['n'])}, $\\sigma$={float(data['sigma']):.2g})"
    # )
    ax.legend()

    # Save figure
    fig.tight_layout()
    if save_figs:
        figure_path = os.path.join(plots_folder_path, "exp4_init_sensitivity")
        export_figure(fig, figure_path)


def main():
    # Init plots folder
    data_folder_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    plots_folder_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
    os.makedirs(plots_folder_path, exist_ok=True)

    # Whether to save figures
    save_figs = True

    # Plot experiments
    # plot_experiment_1(data_folder_path, plots_folder_path, save_figs)
    # plot_experiment_2(data_folder_path, plots_folder_path, save_figs)
    # plot_experiment_3(data_folder_path, plots_folder_path, save_figs)
    plot_experiment_4(data_folder_path, plots_folder_path, save_figs)

    plt.show()


if __name__ == "__main__":
    main()
