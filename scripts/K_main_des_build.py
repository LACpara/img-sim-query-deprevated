import os
import json
import numpy as np
import pandas as pd
import sklearn.metrics as metrics

from typing import List, Dict, Tuple, Optional
from sklearn.cluster import KMeans
from pathlib import Path
from tqdm import tqdm


METRICS = [
    ("Silhouette", metrics.silhouette_score),
    ("Calinski-harabasz", metrics.calinski_harabasz_score),
    ("Davies-Bouldin", metrics.davies_bouldin_score),
]


def load_data(data_dir: Path):
    datas = []
    for file_name in tqdm(os.listdir(data_dir), desc="Data loading"):
        suffix = file_name.split(".")[-1]
        if suffix == "npy":
            file_path = data_dir / file_name
            data = np.load(file_path)
            datas.append(data)
    datas = np.concat(datas, axis=0)
    return datas


def hyperparam_search(datas, cache_dir: Optional[Path] = None):
    all_results = {}
    all_centers = []
    min_k = 3
    max_k = 15
    for k in range(min_k, max_k + 1):
        print(f"[ K == {k:3d} ]")
        results, centers = get_k_cluster(datas, k)
        all_results[k] = results

        results["indices"] = k - min_k
        all_results[k] = results
        all_centers.append(centers)
    
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        result_cache_path = cache_dir / "kmeans-results.json"
        with open(result_cache_path, "w", encoding="utf-8") as fp:
            json.dump(all_results, fp)
        
        all_centers = np.concat(all_centers)
        np.save(cache_dir / "centers.npy", arr=all_centers)


def get_k_cluster(datas: np.ndarray, k: int) -> Tuple[Dict, np.ndarray]:
    kmeans = KMeans(n_clusters=k, init="k-means++", random_state=42, verbose=1)
    cluster_label = kmeans.fit_predict(datas)
    cluster_centers = kmeans.cluster_centers_
    # results = calculate_metrics(datas, cluster_label)
    # results.update({"wscc_score": kmeans.inertia_})
    results = {"wscc_score": kmeans.inertia_}
    return results, cluster_centers


def calculate_metrics(X, cluster_labels) -> Dict:
    results = {}
    for name, func in METRICS:
        results[name] = func(X, cluster_labels)
    return results


if __name__ == "__main__":
    WORKSPACE = Path(__file__).parent.parent
    PERSIST_DIR = WORKSPACE / "persist"
    DATA_DIR = PERSIST_DIR / "sift"

    datas = load_data(DATA_DIR)

    hyperparam_search(datas, PERSIST_DIR / "cache" / "kmeans")