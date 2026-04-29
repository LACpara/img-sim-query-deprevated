import os
import json
import numpy as np
import matplotlib.pylab as plt

from pathlib import Path
from sklearn.cluster import KMeans


if __name__ == "__main__":
    WORKSPACE = Path(__file__).parent.parent
    PERSIST_DIR = WORKSPACE / "persist"
    DATA_DIR = PERSIST_DIR / "cache" / "kmeans"
    DATA_PATH = DATA_DIR / "kmeans-results.json"

    with open(DATA_PATH, "r", encoding="utf-8") as fp:
        data = json.load(fp)
        
        x = []
        y = []

        for rec in data:
            x.append(rec["k"])
            y.append(rec["wscc_score"])

    fig = plt.figure(figsize=(6, 5), dpi=100)
    ax = fig.add_subplot(111)

    ax.plot(x, y, "-*")
    ax.set_title("WCSS with different values of K (Kmeans)")
    ax.set_xlabel("K")
    ax.set_ylabel("WCSS")
    
    plt.savefig(PERSIST_DIR / "Elbow.svg", dpi=300, format="svg")
    plt.show()