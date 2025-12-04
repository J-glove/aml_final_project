"""
To be run before main.py on the dataset

Calculates H_0 and H_1 persistence diagrams (PD) for each image in dataset and saves them.
Uses Gudhi CubicalPersistence to perform the PD computation
"""



import numpy as np
import gudhi
import os
from gudhi.sklearn.cubical_persistence import CubicalPersistence
from gudhi.representations import PersistenceImage, DiagramSelector
import re
from pathlib import Path

import pandas as pd
from skimage import io
from torchvision import transforms
import pydicom

PD_BASE_PATH = os.path.join(os.getenv("HOME"), "data/raw_data/CBIS-DDSM/persistence_diagram")


def build_uid_to_path_map(root_dir):
    
    uid_map = {}
    for dcm_path in Path(root_dir).rglob("*.dcm"):
        try:
            ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
            series_uid = ds.SeriesInstanceUID
            uid_map[series_uid] = str(dcm_path)
        except Exception as e:
            
            print(f"Failed to read {dcm_path}: {e}")
    print(f"Built UID map with {len(uid_map)} entries from {root_dir}")
    
    # Debug
    print("Map entries:")
    i = 0
    for uid, path in uid_map.items():
        print(path)
        i += 1
        if i==10:
            break


    return uid_map


def main():
    print("Generating the UID map")
    uid_mapping = build_uid_to_path_map(os.path.join(os.getenv('HOME'), "data/raw_data/CBIS-DDSM/CBIS-DDSM"))
    cc = CubicalPersistence([0,1])

    failed_images = 0
    i = 1
    total = len(uid_mapping)
    for uid, path in uid_mapping.items():
        print(f"Currently processing image #{i}/{total}")
        i += 1

        try:
            ds = pydicom.dcmread(path)
            img = ds.pixel_array
        except Exception as e:
            print(f"Could not load dicom for uid: {uid}")
            failed_images += 1
            
        img = img / 65535
        img = img.astype(np.float32)

        if img.ndim > 2:
            img = img[..., 0]

        diagrams = cc.transform([img])
        diagrams = diagrams[0]

        # Save diagrams
        out_path = os.path.join(PD_BASE_PATH, uid)
        os.mkdir(out_path)
        for index, diagram in enumerate(diagrams):
            np.save(os.path.join(out_path, f"dim_{index}.npy"), diagram)

    print(f"A total of {failed_images} failed to be loaded")


if __name__=="__main__":
    main()