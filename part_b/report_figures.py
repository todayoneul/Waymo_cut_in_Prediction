"""실험 결과 JSON에서 보고서용 그래프를 그린다."""
from common import BLUE, NAVY, TEAL, axes, read_result, save_figure


def ap_plot(data, labels, xlabel, title, filename):
    ax = axes((8.5, 3.6))
    scores = [data[k]["ap"] for k in labels]
    for i, score in enumerate(scores):
        ax.scatter(score, i, color=BLUE, s=65)
        ax.annotate(f"{score:.5f}", (score, i), xytext=(9, 0),
                    textcoords="offset points", va="center", color=NAVY)
    ax.set_yticks(range(len(labels)), labels.values())
    ax.invert_yaxis()
    span = max(max(scores) - min(scores), 0.001)
    ax.set_xlim(min(scores) - span * .15, max(scores) + span * .32)
    ax.margins(y=.17)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", weight="bold", color=NAVY)
    ax.grid(axis="x", color="#E3EAF2")
    return save_figure(ax, filename, report=True)


def regularization():
    results = read_result("stage6_5_recheck")["primary"]
    labels = {"R": "No dropout", "RBN": "Batch normalization",
              "R15": "Dropout 15%", "R30": "Dropout 30%", "R35": "Dropout 35%"}
    return ap_plot(results, labels, "Mean AP across five monitors",
                   "Regularization of the residual MLP (76)", "monitor_ap")


def cross_validation():
    results = read_result("stage7_outer")
    return ap_plot(results["summary"], results["names"], "Pooled out-of-fold AP",
                   "Train 5-fold cross-validation", "train_ap")


def precision_recall():
    results = read_result("stage8_validation")["metrics"]
    ax = axes((8.5, 4.8))
    for key, name, color in [("G", "Gap (83)", BLUE), ("AG", "Gap + Dynamics (87)", TEAL)]:
        row = results[key]
        recall, precision = zip(*row["pr"])
        label = f"{name}   AP {row['average_precision']:.5f}"
        ax.step(recall, precision, where="post", label=label, color=color, lw=1.6)
        ax.scatter(row["recall"], row["precision"], color=color, edgecolors="white", zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Recall", ylabel="Precision")
    ax.set_title("Validation precision–recall curves", loc="left", weight="bold", color=NAVY)
    ax.grid(color="#E3EAF2")
    ax.legend(frameon=False, loc="lower left")
    return save_figure(ax, "validation_pr", report=True)


def learning_curve():
    # 각 초기값에서 학습이 끝나기 전까지 공통으로 관측한 구간만 사용한다.
    row = read_result("stage3_depth")["summary"]["skip"]
    monitor, fit = zip(*row["mean_curve"])
    assert len(fit) == row["common_end"]
    epoch = range(1, len(fit) + 1)
    peak = monitor.index(max(monitor)) + 1
    ax = axes((8.5, 4.1))
    ax.plot(epoch, fit, "o-", color=BLUE, label="Fit", markersize=4, lw=2)
    ax.plot(epoch, monitor, "s-", color=TEAL, label="Monitor", markersize=4, lw=2)
    ax.axvline(peak, ls="--", lw=1, color=NAVY, alpha=.6)
    ax.annotate(f"Peak Monitor AP {max(monitor):.3f} (epoch {peak})",
                (peak, max(monitor)), xytext=(9, 13), textcoords="offset points", color=NAVY)
    ax.set_xticks(list(epoch)[::2])
    ax.set(xlabel="Epoch", ylabel="Mean AP", ylim=(.70, .99))
    ax.set_title("Residual MLP without dropout  /  First monitor, five initializations",
                 loc="left", color=NAVY, weight="bold", fontsize=12)
    ax.grid(axis="y", color="#E3EAF2")
    ax.legend(frameon=False, loc="upper left")
    return save_figure(ax, "learning_curve", report=True)


def dropout_placement():
    first = read_result("stage5_2_deep_reg")["summary"]
    more = read_result("stage5_2_extension")["summary"]
    rates = [5, 10, 15, 20, 25, 30, 35, 40, 50]
    middle = [5, 10, 15, 20, 30]
    all_layers = [first["adam"]["ap"]] + [(first | more)[f"all{p}"]["ap"] for p in rates]
    mid_only = [first["adam"]["ap"]] + [first[f"mid{p}"]["ap"] for p in middle]
    ax = axes((8.5, 4.1))
    ax.plot([0] + rates, all_layers, "o-", color=BLUE, lw=2, label="All hidden layers")
    ax.plot([0] + middle, mid_only, "s--", color=TEAL, lw=2, label="Middle layer only")
    ax.set_xticks(range(0, 51, 5))
    ax.set(xlabel="Dropout (%)", ylabel="Mean Monitor AP", ylim=(.8185, .8255))
    ax.set_title("Dropout placement  /  First monitor, five initializations",
                 loc="left", color=NAVY, weight="bold", fontsize=12)
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.grid(axis="y", color="#E3EAF2")
    ax.legend(frameon=False, loc="upper left")
    return save_figure(ax, "dropout_placement", report=True)


if __name__ == "__main__":
    for draw in (learning_curve, dropout_placement, regularization, cross_validation, precision_recall):
        print(draw().name)
