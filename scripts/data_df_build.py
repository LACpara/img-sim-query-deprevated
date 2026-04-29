import os
import cv2
import pandas as pd
import numpy as np

from pathlib import Path
from tqdm import tqdm


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "datasets" / "caltech-101"
    PERSIST_DIR = PROJECT_ROOT / "persist"

    datadict = {
        "width": [],
        "height": [],
        "image path": [],
        "label": []
    }
    
    for label_name in tqdm(os.listdir(DATA_DIR)):
        labeled_img_dir = DATA_DIR / label_name
        for img_name in os.listdir(labeled_img_dir):
            img_path = labeled_img_dir / img_name

            img = cv2.imread(img_path)
            h, w, _ = img.shape
            datadict["width"].append(w)
            datadict["height"].append(h)
            datadict["image path"].append(img_path)
            datadict["label"].append(label_name)
    
    print('读取完毕，构建表格并保存')
    df = pd.DataFrame(datadict)
    df.index.name = "image id"

    save_path = PERSIST_DIR / "dataset.csv"
    df.to_csv(save_path)