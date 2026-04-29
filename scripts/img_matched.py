import chromadb as db
import pandas as pd
import numpy as np
import json
import cv2

from functools import reduce
from scipy.spatial.distance import cosine
from pathlib import Path
from typing import Callable
from tqdm import tqdm

class RawFeatureExtractor:
    def __init__(self):
        self.extractor = cv2.SIFT.create()
    
    def __call__(self, image: cv2.typing.MatLike):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kp, des = self.extractor.detectAndCompute(gray, None)
        return des


class KMainFeaturesExtractor:
    def __init__(self, kmain_features: np.ndarray):
        self.kmain = kmain_features
        self.K = kmain_features.shape[0]

    def __call__(self, raw_features: np.ndarray):
        out = np.zeros(shape=(self.K, ))
        for f in raw_features:
            labels = [cosine(f, mf) for mf in self.kmain]
            idx = np.argmin(labels)
            out[idx] += 1
        return out
    

def compose(*extractors):
    return lambda x: reduce(lambda in_, g: g(in_), extractors, x)


class ImageSimiliarMatcher:
    def __init__(self,
                 features_set: db.Collection,
                 feature_extractor: Callable[[cv2.typing.MatLike], np.ndarray]):
        self.set = features_set
        self.extractor = feature_extractor
    
    def match(self, target_image_path: Path, topK: int = 10):
        image = cv2.imread(target_image_path)
        feature = self.extractor(image)
        results = self.set.query(
            query_embeddings=feature,
            n_results=topK,
            include=["distances"]
        )
        ids = results["ids"][0]
        distances = results["distances"][0]
        return ids, distances


if __name__ == "__main__":
    WORKSPACE = Path(__file__).parent.parent
    PERSIST_DIR = WORKSPACE / "persist"
    DATA_DIR = PERSIST_DIR / "sift"
    KMAIN_FEATURES_PATH = PERSIST_DIR / "cluster_centers.npy"
    VECDB_PATH = PERSIST_DIR / "vecDB"
    FEATURES_SET_NAME = "sift-features"
    VECDB_PATH.mkdir(parents=True, exist_ok=True)

    client = db.PersistentClient(VECDB_PATH)
    features_set = client.get_collection(name=FEATURES_SET_NAME)
    
    kmain_features = np.load(KMAIN_FEATURES_PATH)

    extractor = compose(
        RawFeatureExtractor(),
        KMainFeaturesExtractor(kmain_features)
    )

    matcher = ImageSimiliarMatcher(
        features_set=features_set,
        feature_extractor=extractor
    )

    OUTPUT_DIR = PERSIST_DIR / "output"
    IMAGE_DATASET_PATH = PERSIST_DIR / "dataset.csv"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    test_nums = 100

    image_id_2_path = pd.read_csv(IMAGE_DATASET_PATH)[["image id", "image path"]]

    match_results = {}
    
    for image_path in tqdm(image_id_2_path["image path"].sample(n=test_nums, random_state=512)):
        res_ids, distances = matcher.match(image_path)
        matched = {"matched id": [], "distance": []}
        for id_, dis in zip(res_ids, distances):
            matched["matched id"].append(id_)
            matched["distance"].append(dis)

        try:
            image_file_name = image_path.split("\\")[-1]
            image_file_basename = image_file_name.split(".")[0]
            image_id = int(image_file_basename.split('_')[-1])
            match_results[f"image-{image_id}"] = matched
        except Exception as e:
            print(image_path)
            print(image_file_basename)

    MATCH_RESULT_PERSIST_PATH = OUTPUT_DIR / "matched-test-results.json"
    with open(MATCH_RESULT_PERSIST_PATH, "w", encoding="utf-8") as fp:
        json.dump(match_results, fp, indent=2)