import os
import cv2
import json
import numpy as np
import pandas as pd
import chromadb

from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Protocol, Sequence, Any, Optional


class ResultCollector(Protocol):
    def add(self, id_: Any, keypoints: Sequence[cv2.KeyPoint], descriptors: cv2.typing.MatLike): ...


def get_gray(img_path: str) -> cv2.typing.MatLike:
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray


def use_sift(image_paths: pd.Series, result_collector: ResultCollector):
    sift = cv2.SIFT.create()
    for image_id, img_path in tqdm(image_paths.items(), total=len(image_paths)):
        gray = get_gray(img_path)
        kp, des = sift.detectAndCompute(gray, None)
        if des is None:
            continue
        result_collector.add(image_id, kp, des)


def keypoint_serialize(keypoints: Sequence[cv2.KeyPoint], *, save_path: Optional[Path] = None) -> List[Dict]:
    keypoint_json_datas = [{
        "x": kp.pt[0],
        "y": kp.pt[1],
        "size": kp.size,
        "angle": kp.angle,
        "octave": kp.octave,
        "response": kp.response,
        "class_id": kp.class_id
    } for kp in keypoints]
    if save_path is None:
        return keypoint_json_datas
    with open(save_path, 'w', encoding="utf-8") as fp:
        json.dump(keypoint_json_datas, fp, indent=2)


def keypoint_deserialize(file_path: Path) -> List[cv2.KeyPoint]:
    with open(file_path, "r", encoding="utf-8") as fp:
        keypoint_json_data = json.load(fp)
        keypoints = [cv2.KeyPoint(**kp_json)
                     for kp_json in keypoint_json_data]
    return keypoints


class Collector:
    def __init__(self):
        self.records = {"id": [], "kp nums": [], "des cap": []}

    def add(self,
            id_: Any,
            keypoints: Sequence[cv2.KeyPoint],
            descriptors: cv2.typing.MatLike):

        self.records['id'].append(id_)
        self.records['kp nums'].append(len(keypoints))
        self.records['des cap'].append(descriptors.nbytes / 1024)


class ChromdbCollector:
    def __init__(self, base_dir: Path, extract_method_name: str):
        persist_dir = base_dir / "vectorDB" / "SimpleExtract"
        persist_dir.parent.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(persist_dir)
        self.features = self.client.get_or_create_collection(
            name=f"By_{extract_method_name}",
            configuration={"hnsw": {"space": "cosine"}}
        )

    def add(self,
            id_: Any,
            keypoints: Sequence[cv2.KeyPoint],
            descriptors: cv2.typing.MatLike):
        
        self.features.upsert(
            ids=[f"{id_:04d}-{i:04d}" for i in range(len(keypoints))],
            embeddings=descriptors.tolist(),
            metadatas=keypoint_serialize(keypoints),
        )


class DiskCollector:
    def __init__(self, save_dir: Path, init: bool=True):
        if init:
            import shutil
            shutil.rmtree(save_dir)
        self.save_dir = save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
    
    def add(self,
            id_: Any,
            keypoints: Sequence[cv2.KeyPoint],
            descriptors: cv2.typing.MatLike):
        keypoint_serialize(save_path=self.save_dir / f"{id_}.json", keypoints=keypoints)
        np.save(file=self.save_dir / f"{id_}.npy", arr=descriptors)

class Compose:
    def __init__(self, *collectors: ResultCollector):
        self.collector_list = collectors
    
    def add(self,
            id_: Any,
            keypoints: Sequence[cv2.KeyPoint],
            descriptors: cv2.typing.MatLike):
        for collector in self.collector_list:
            collector.add(id_, keypoints, descriptors)


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).parent.parent
    PERSITS_DIR = PROJECT_ROOT / "persist"
    DATASET_PATH = PERSITS_DIR / "dataset.csv"



    image_paths = pd.read_csv(DATASET_PATH, index_col=0)["image path"]

    sample_nums = "Full"
    if isinstance(sample_nums, int) and sample_nums > 0:
        image_paths = image_paths.sample(sample_nums, random_state=42)

    info_collector = Collector()
    # chromdb_collector = ChromdbCollector(PERSITS_DIR, "sift")
    disk_collector = DiskCollector(PERSITS_DIR / "sift")
    collector: ResultCollector = Compose(info_collector, disk_collector)

    use_sift(image_paths, collector)

    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(10, 5), dpi=100)
    ax1, ax2 = fig.subplots(1, 2)
    hist_kwargs = {
        "color": "steelblue",
        "density": True,
        "alpha": 0.8,
        "edgecolor": "black"
    }
    ax1.hist(info_collector.records["kp nums"], **hist_kwargs)
    ax2.hist(info_collector.records["des cap"], **hist_kwargs)

    ax1.set_title("The numbers of Key Point per Image")
    ax2.set_title("Occupation (K) of Descriptor per Image")

    plt.suptitle(f"{sample_nums} samples statiscts", fontsize=20)
    plt.savefig(str(PERSITS_DIR / "The numbers of extracted features contribution.png"))
    plt.show()