import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from pandas import read_json
from argparse import ArgumentParser


def plot_recall_vs_time(dataset, branch, PROJECT_ROOT):
    recall_file = PROJECT_ROOT / f"result/{dataset}/pir.jsonl"
    df = read_json(recall_file, lines=True)
    df = df[df["branch"] == branch]

    fig, ax = plt.subplots(figsize=(3, 3), layout="constrained")
    for pack in [1, 0]:
        mean_recall = []
        std_recall = []
        mean_time = []
        std_time = []

        df_pack = df[df["pack"] == pack]
        for beamw in np.arange(2, 32, 2):
            df_beamw = df_pack[df_pack["beamw"] == beamw]
            if df_beamw.empty:
                continue
            df_recall = df_beamw["recall@10"]
            df_time = df_beamw["server-time-s"] * 1000  # convert to milliseconds
            mean_recall.append(df_recall.mean())
            std_recall.append(df_recall.std())
            mean_time.append(df_time.mean())
            std_time.append(df_time.std())

        ax.errorbar(
            mean_time,
            mean_recall,
            xerr=std_time,
            yerr=std_recall,
            marker="o",
            linestyle="--" if pack == 0 else "-",
            color=f"C{pack}",
            label=f"SPRINT ({'w/' if pack == 1 else 'w/o'} packing)",
        )

    ax.set_xlabel("Total Server Time Per Query (ms)")
    ax.set_ylabel("10-Recall@10")
    ax.set_title(f"{dataset.title()}: Recall vs Time")
    ax.grid(True)
    ax.legend()

    img_file = PROJECT_ROOT / f"img/{dataset}/time.pdf"
    img_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(img_file)
    plt.close(fig)


def plot_batch_recall_vs_time(dataset, branch, batchsize, PROJECT_ROOT):
    recall_file = PROJECT_ROOT / f"result/{dataset}/pir.jsonl"
    batch_recall_file = PROJECT_ROOT / f"result/{dataset}/batch.jsonl"

    mean_recall = []
    std_recall = []
    mean_time = []
    std_time = []

    df = read_json(recall_file, lines=True)
    df = df[(df["branch"] == branch) & (df["pack"] == 1)]

    for beamw in np.arange(2, 20, 2):
        df_beamw = df[df["beamw"] == beamw]
        if df_beamw.empty:
            continue
        df_recall = df_beamw["recall@10"]
        df_time = df_beamw["server-time-s"] * 1000  # convert to milliseconds
        mean_recall.append(df_recall.mean())
        std_recall.append(df_recall.std())
        mean_time.append(df_time.mean())
        std_time.append(df_time.std())

    batch_mean_recall = []
    batch_std_recall = []
    batch_mean_time = []
    batch_std_time = []

    df = read_json(batch_recall_file, lines=True)
    df = df[
        (df["branch"] == branch) & (df["batchsize"] == batchsize) & (df["pack"] == 1)
    ]

    if dataset == "yahoomusic":
        BEAMW = np.arange(10, 320, 20)
    else:
        BEAMW = np.arange(2, 32, 2)

    for beamw in BEAMW:
        df_beamw = df[df["beamw"] == beamw]
        if df_beamw.empty:
            continue
        df_recall = df_beamw["recall@10"]
        df_time = df_beamw["server-time-s"] * 1000  # convert to milliseconds
        batch_mean_recall.append(df_recall.mean())
        batch_std_recall.append(df_recall.std())
        batch_mean_time.append(df_time.mean() / batchsize)
        batch_std_time.append(df_time.std() / batchsize)

    fig, ax = plt.subplots(figsize=(3, 3), layout="constrained")

    ax.errorbar(
        batch_mean_time,
        batch_mean_recall,
        xerr=batch_std_time,
        yerr=batch_std_recall,
        marker="^",
        label="Batch",
        color="C4",
    )
    ax.errorbar(
        mean_time,
        mean_recall,
        xerr=std_time,
        yerr=std_recall,
        marker="o",
        label="Single",
        color="C1",
    )
    ax.set_xlabel("Total Server Time Per Query (ms)")
    ax.set_ylabel("10-Recall@10")
    ax.set_title(f"{dataset.title()}: batch size = {batchsize}")
    ax.grid(True)
    ax.legend()

    img_file = PROJECT_ROOT / f"img/{dataset}/batch_{batchsize}.pdf"
    img_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(img_file)
    plt.close(fig)


def plot_time_vs_branch(dataset, beamw, PROJECT_ROOT):
    recall_file = PROJECT_ROOT / f"result/{dataset}/pir.jsonl"

    mean_time = []
    std_time = []

    df = read_json(recall_file, lines=True)
    df = df[df["beamw"] == beamw]
    n_branch = df["branch"].unique()
    n_branch.sort()

    for branch in n_branch:
        df_branch = df[df["branch"] == branch]
        if df_branch.empty:
            continue
        df_time = df_branch["server-time-s"] * 1000  # convert to milliseconds
        mean_time.append(df_time.mean())
        std_time.append(df_time.std())

    fig, ax = plt.subplots(figsize=(3, 3), layout="constrained")
    ax.errorbar(
        n_branch,
        mean_time,
        yerr=std_time,
        marker="o",
    )
    ax.set_xlabel("Branching Factor")
    ax.set_ylabel("Total Server Time Per Query (ms)")
    ax.set_title(f"{dataset.title()}: Time vs Branch", fontdict={"fontsize": 11})
    ax.grid(True)

    img_file = PROJECT_ROOT / f"img/{dataset}/branch_beamw_{beamw}.pdf"
    img_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(img_file)
    plt.close(fig)


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).parent.parent

    parser = ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Common args
    common = ArgumentParser(add_help=False)
    common.add_argument("--dataset", default="cifar60k", type=str, help="Dataset name")

    # Subcommand: pack
    parser_pack = subparsers.add_parser(
        "pack", parents=[common], help="Plot recall vs time for packing"
    )
    parser_pack.add_argument(
        "--branch", default=4, type=int, help="Tree branching factor"
    )
    parser_pack.set_defaults(
        func=lambda args: plot_recall_vs_time(args.dataset, args.branch, PROJECT_ROOT)
    )

    # Subcommand: batch
    parser_batch = subparsers.add_parser(
        "batch", parents=[common], help="Plot recall vs time for batch search"
    )
    parser_batch.add_argument(
        "--branch", default=4, type=int, help="Tree branching factor"
    )
    parser_batch.add_argument(
        "--batchsize", default=10, type=int, help="Batch size for search"
    )
    parser_batch.set_defaults(
        func=lambda args: plot_batch_recall_vs_time(
            args.dataset, args.branch, args.batchsize, PROJECT_ROOT
        )
    )

    # Subcommand: branch
    parser_branch = subparsers.add_parser(
        "branch", parents=[common], help="Plot time vs branch"
    )
    parser_branch.add_argument("--beamw", default=4, type=int, help="Beam width")
    parser_branch.set_defaults(
        func=lambda args: plot_time_vs_branch(args.dataset, args.beamw, PROJECT_ROOT)
    )

    args = parser.parse_args()
    args.func(args)
