import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import json
import os

from tqdm import tqdm
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).parent.parent
PERSIST_DIR = PROJECT_ROOT / "persist"
DATA_DIR = PERSIST_DIR / "sift"

def load_data(data_dir: Path = DATA_DIR,
              cache_path: Path = PERSIST_DIR / "cache" / "raw-feature-eda-dataload.csv",
              use_cache: bool = True):

    if use_cache and cache_path.exists():
        chunks = []
        for chunk in tqdm(pd.read_csv(cache_path, chunksize=1000)):
            chunks.append(chunk)
        return pd.concat(chunks, ignore_index=True)

    datas = defaultdict(list)
    for file_name in tqdm(os.listdir(data_dir), desc="Data loading"):
        filebasename, filetype = file_name.split('.')
        if filetype == "json":
            with open(data_dir / file_name, "r", encoding="utf-8") as fp:
                kp = json.load(fp)
            
            for kp_json in kp:
                for key, val in kp_json.items():
                    datas[key].append(val)
                datas["image id"].append(filebasename)
    
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    datas = pd.DataFrame(datas)
    datas.to_csv(cache_path)
    return datas


def draw_hist(X, ax, title):
    hist_kwargs = {
        "alpha": 0.5,
        "kde": True,
        "color": "steelblue",
        "edgecolor": "black",
        "stat": "count",
        "bins": 50
    }
    sns.histplot(X, ax=ax, **hist_kwargs)
    ax.set_title(title)


if __name__ == "__main__":
    datas = load_data()
    datas = datas["image id"].value_counts()
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)

    draw_hist(datas, ax, "The numbers of Key Point per Image Contribution")

    SAVE_PATH = str(PERSIST_DIR / "The numbers of extracted features contribution")
    plt.savefig(SAVE_PATH, dpi=300, format="svg")
    plt.show()
