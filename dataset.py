"""
This code pulled from https://github.com/yaoppeng/TopoClassification/tree/master
(Source Repo for PHG-Net Paper)

Modified slightly
"""


import os
import numpy as np
from batchgenerators.utilities.file_and_folder_operations import *
from skimage import io
import pandas as pd
from torch.utils.data import Dataset
from einops import repeat
#import cv2
import pydicom
from pathlib import Path

import re


"""
CBIS DDSM was downloaded with different paths from the metadata files, these functions map the metadata paths to
actual paths without having to redownload cbisddsm
"""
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
    
    return uid_map

def extract_uid_from_image_path(image_path_str):
    # Split path and find tokens that look like DICOM UIDs
    tokens = re.split(r"[\\/]", image_path_str)
    uid_candidates = [t for t in tokens if t.startswith("1.3.")]
    if not uid_candidates:
        raise ValueError(f"Could not find UID in image_path: {image_path_str}")
    return uid_candidates[-1]  # assume last UID is SeriesInstanceUID



class MammographyDataset(Dataset):
    def __init__(self, transform, train):
        super().__init__()
        self.train = train

        train_df = pd.read_csv("/home/ubuntu/data/raw_data/CBIS-DDSM/calc_case_description_train_set.csv")
        val_df = pd.read_csv("/home/ubuntu/data/raw_data/CBIS-DDSM/calc_case_description_test_set.csv")

        
        if train:
            self.cases = train_df.image_path.tolist()
        else:
            self.cases = val_df.image_path.tolist()
        if train:
            print(f"train cases: {len(self.cases)}")
        else:
            print(f"val cases: {len(self.cases)}")

        if train:
            self.df = train_df
        else:
            self.df = val_df

        #self.img_path = img_path
        self.transform = transform
        self.class_name = {'BENIGN_WITHOUT_CALLBACK': 0, 'BENIGN': 0, 'MALIGNANT': 1}

        pd_base_dir = os.path.join("/home/ubuntu/data/raw_data/CBIS-DDSM")
        self.pd_dir = os.path.join(pd_base_dir, "persistence_diagram")
        self.uid_map = build_uid_to_path_map("/home/ubuntu/data/raw_data/CBIS-DDSM/CBIS-DDSM")

        # ---  create mapping to actual paths ---
        self.case_paths = []
        missing = 0

        cases_copy = self.cases.copy()
        for case in self.cases:
            try:
                uid = extract_uid_from_image_path(case)
                real_path = self.uid_map.get(uid, None)

                # Exclude missing datapoint
                if uid =='1.3.6.1.4.1.9590.100.1.2.301274526212688093216865516844214433439':
                    cases_copy.remove(case)

                if real_path is None:
                    #print(f"No path found for UID: {uid}")
                    missing += 1
                else:
                    self.case_paths.append(real_path)
            except Exception as e:
                print(f"Failed to resolve case '{case}': {e}")
                self.case_paths.append(None)
                missing += 1

        self.cases=cases_copy
        if missing > 0:
            print(f"WARNING: {missing} / {len(self.cases)} cases could not be mapped to real paths.")
        print(f"Cases: {len(self.cases)}")
        print(f"Case_paths: {len(self.case_paths)}")


    def __getitem__(self, i):
        #print(f"index is {i}")
        base_path = os.path.join(os.getenv('HOME'), "data/raw_data/CBIS-DDSM")
        case = self.cases[i]
        real_path = self.case_paths[i]
        path = os.path.join(base_path, real_path)
        #img = io.imread(path)

        # Alternate load - imread does not account for occasional extra bit
        ds = pydicom.dcmread(path)
        img = ds.pixel_array  
        
        img = img / 65535  # uint16 -> float
        img = img.astype(np.float32)

        if len(img.shape) == 2:
            img = repeat(img, 'h w -> h w 3')

        if self.transform is not None:
            img = self.transform(img)

        # This may cause issues - reading full image path rather than other things (ROI Mask and stuff)
        label = self.class_name[self.df[self.df["image_path"] == case]["pathology"].tolist()[0]]

        # load persistent diagram - this time with consistent mapping
        pd_uid = extract_uid_from_image_path(case)
        pd = [np.load(os.path.join(self.pd_dir, pd_uid, f'dim_{x}.npy')) for x in range(0, 2)]
        pd = process_pd(pd, dims=[0, 1], samples=150, case=case)

        return img, label, pd

    def __len__(self):
        return len(self.cases)
    

# These functions taken directly from source repo
def process_pd(pd, dims=None, samples=None, case=None):
    # print(samples)
    if dims is None:
        dims = [0, 1, 2]

    for dim in dims:
        if samples is not None:
            # print(pd[dim][(pd[dim][:, 1] - pd[dim][:, 0]).argsort()[::-1][:samples]])

            pd[dim] = pd[dim][(pd[dim][:, 1]-pd[dim][:, 0]).argsort()[::-1][:samples], :]

        # add position encoding
        # pd[dim] = pc_normalize(np.concatenate([pd[dim], np.ones((pd[dim].shape[0], 1), dtype=pd[dim].dtype) * dim], axis=1))
        pd[dim] = np.concatenate([pd[dim], np.ones((pd[dim].shape[0], 1), dtype=pd[dim].dtype) * dim], axis=1)

    pd = np.vstack(pd)
    # pd = pd[(pd[:, 1]-pd[:, 0]).argsort()[::-1][:samples], :]

    # pd = pd[(pd[:, 1] - pd[:, 0]).argsort()[::-1][:], :]
    pd = pc_normalize(pd)

    # print(case, pd.shape)
    return pd.transpose((1, 0))  # np.vstack(pd)

def pc_normalize(pc):
    #print(f"pd val is : {pc}")
    # pd cleaning - remove inf and nan's
    if pc.size == 0:
        return pc  
    pc = pc[~np.isnan(pc).any(axis=1)]
    pc = pc[np.isfinite(pc).all(axis=1)]
    if pc.size == 0:
        return pc
    
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    #print(f"After - centroid: {pc}")
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc
