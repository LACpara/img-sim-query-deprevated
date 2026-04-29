import os
import json
import joblib
import numpy as np
import pandas as pd
import chromadb as db

from tqdm import tqdm
from sklearn.cluster import KMeans
from scipy.spatial.distance import cosine
from pathlib import Path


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


def get_features(file_path: Path, KMain_featuers: np.ndarray):
    raw_features = np.load(file_path)
    features = np.zeros(shape=(KMain_featuers.shape[0], ))
    for f in raw_features:
        idx = np.argmin([cosine(f, mf) for mf in KMain_featuers])
        features[idx] += 1
    return features

from pathlib import Path
import numpy as np


def get_features_fast(file_path: Path, KMain_features: np.ndarray):
    raw_features = np.load(file_path)

    # 防止整数类型导致后续除法问题
    raw_features = raw_features.astype(np.float32, copy=False)
    KMain_features = KMain_features.astype(np.float32, copy=False)

    # L2 归一化
    raw_norm = raw_features / np.clip(
        np.linalg.norm(raw_features, axis=1, keepdims=True),
        1e-12,
        None
    )
    main_norm = KMain_features / np.clip(
        np.linalg.norm(KMain_features, axis=1, keepdims=True),
        1e-12,
        None
    )

    # 余弦距离最小 <=> 余弦相似度最大
    similarity = raw_norm @ main_norm.T
    idx = np.argmax(similarity, axis=1)
    features = np.bincount(
        idx,
        minlength=KMain_features.shape[0]
    ).astype(np.float32)

    return features


def stratified_sample(df: pd.DataFrame, sample_nums: int, label_field: str):
    freqs = df[label_field].value_counts() / df.shape[0]
    sample_nums = (freqs * sample_nums).astype(int)
    def _stratified_sample(group):
        name = group.name
        n = sample_nums[name]
        return group.sample(n, random_state=42)
    
    samples = df.groupby(label_field).apply(_stratified_sample)
    return samples.reset_index()



if __name__ == "__main__":
    WORKSPACE = Path(__file__).parent.parent
    PERSIST_DIR = WORKSPACE / "persist"
    DATA_DIR = PERSIST_DIR / "sift"
    FEATURES_SET_NAME = "sift-features"
    KMAIN_FEATURES_PATH = PERSIST_DIR / "cluster_centers.npy"
    VECDB_PATH = PERSIST_DIR / "vecDB"
    MODEL_CACHE_DIR = PERSIST_DIR / "model"
    
    VECDB_PATH.mkdir(parents=True, exist_ok=True)
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)


    K = 10
    METHOD_NAME = "SIFT"
    USE_CACHE = True
    MODEL_CACHE_PATH = MODEL_CACHE_DIR / f"kmeans(k={K})_{METHOD_NAME}.model"

    if USE_CACHE and MODEL_CACHE_PATH.exists():
        kmeans = joblib.load(MODEL_CACHE_PATH)
    else:
        datas = load_data(DATA_DIR)
        kmeans = KMeans(n_clusters=K, init="k-means++", random_state=42, verbose=1)
        kmeans.fit(datas)
        joblib.dump(kmeans, MODEL_CACHE_PATH)
    
    cluster_centers = kmeans.cluster_centers_
    np.save(KMAIN_FEATURES_PATH, arr=cluster_centers)

    ids = []
    features = []

    IMG_INFO_PATH = PERSIST_DIR / "dataset.csv"
    SAMPLE_NUMS = None

    img_info = pd.read_csv(IMG_INFO_PATH)

    if isinstance(SAMPLE_NUMS, int):
        img_samples = stratified_sample(img_info, SAMPLE_NUMS, "label")["image id"]
        img_samples.to_csv(PERSIST_DIR / "samples.csv")
    else:
        img_samples = img_info["image id"]

    for file in tqdm(img_samples, desc="Feature extracting"):
        npy_path = DATA_DIR / f"{file}.npy"
        if not npy_path.exists():
            continue
            
        feature = get_features_fast(npy_path, cluster_centers)
        ids.append(f"image-{file}")
        features.append(feature.tolist())
    
    client = db.PersistentClient(path=VECDB_PATH)
    try:
        featuresets = client.get_collection(FEATURES_SET_NAME)
        client.delete_collection(FEATURES_SET_NAME)
    except Exception:
        pass

    featuresets = client.create_collection(FEATURES_SET_NAME, configuration={"hnsw": {"space": "cosine"}})
    
    batch_size = 100
    total = len(features)
    for start in tqdm(range(0, total, batch_size)):
        batch_ids = ids[start : start + batch_size]
        batch_fs  = features[start : start + batch_size]
        featuresets.add(ids=batch_ids, embeddings=batch_fs)