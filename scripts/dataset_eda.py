import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


if __name__ == "__main__":
    WORKSPACE = Path(__file__).parent.parent
    PERSIST_DIR = WORKSPACE / "persist"
    IMAGE_INFO_PATH = PERSIST_DIR / "dataset.csv"

    data = pd.read_csv(IMAGE_INFO_PATH)

    # fig = plt.figure(figsize=(8, 10))
    # ax = fig.add_subplot(111)
    # ax.set_aspect("equal", adjustable="box")
    # sns.histplot(
    #     data,
    #     x="width",
    #     y="height",
    #     ax=ax,
    #     color="r"
    # )
    # plt.savefig(PERSIST_DIR / "size distribution.svg", dpi=300, format='svg')
    # plt.show()

    split = 10
    lbls = data['label'].value_counts().sort_values(ascending=False)
    topks, orthers = lbls[:split], lbls[split:]
    ks = topks.sum()
    rs = orthers.sum()
    n = lbls.sum()
    print(ks / n)
    print(rs / n)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111)
    topks[f"The remaining {len(lbls) - split} categories"] = orthers.sum()
    colors = sns.color_palette("Blues", len(topks))
    wedgets, *_ = ax.pie(topks.to_list(),
           pctdistance=0.85,
           wedgeprops={"width": 0.3, "edgecolor": "white"},
           colors=colors)
    labels = [f"{cnt / n * 100:4.2f}% {lb}" for lb, cnt in topks.items()]
    ax.legend(handles=wedgets, labels=labels, loc="center", frameon=False)
    plt.tight_layout()

    plt.savefig(PERSIST_DIR / "lable contiributess.svg", format="svg", dpi=300)
    plt.show()