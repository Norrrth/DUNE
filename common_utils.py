import json
import os
import pickle
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
DATA_DIR = os.path.join(ROOT_DIR, "data")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_dense_float(arr) -> np.ndarray:
    if sp.issparse(arr):
        arr = arr.toarray()
    return np.asarray(arr, dtype=np.float32)


def _normalize_views(views: List[np.ndarray]) -> List[np.ndarray]:
    normed = []
    for v in views:
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        scaler = StandardScaler()
        v = scaler.fit_transform(v).astype(np.float32)
        normed.append(v)
    return normed


def _extract_2view_image_features(imgs: np.ndarray) -> List[np.ndarray]:
    """Extract 2 classic multi-view features from [N, 3, 32, 32] float32 images in [0, 1]:
    - View 1: 4x4 spatial RGB color moments (mean & std = 96d) + 16-bin RGB histograms (48d) -> 144d
    - View 2: 4x4 spatial oriented gradient magnitude histograms (8 bins x 16 cells = 128d)
    """
    N = imgs.shape[0]
    cells = imgs.reshape(N, 3, 4, 8, 4, 8).transpose(0, 2, 4, 1, 3, 5).reshape(N, 16, 3, 64)
    c_mean = cells.mean(axis=-1).reshape(N, -1)
    c_std = cells.std(axis=-1).reshape(N, -1)
    hists = []
    bins = np.linspace(0.0, 1.0, 17)
    for ch in range(3):
        ch_vals = imgs[:, ch].reshape(N, -1)
        h = np.array([np.histogram(row, bins=bins)[0] for row in ch_vals], dtype=np.float32) / 1024.0
        hists.append(h)
    view1 = np.concatenate([c_mean, c_std] + hists, axis=1)

    gray = 0.2989 * imgs[:, 0] + 0.5870 * imgs[:, 1] + 0.1140 * imgs[:, 2]
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
    gy[:, 1:-1, :] = gray[:, 2:, :] - gray[:, :-2, :]
    mag = np.sqrt(gx ** 2 + gy ** 2 + 1e-8)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi
    bin_idx = np.clip((ang / np.pi * 8).astype(np.int64), 0, 7)

    mag_cells = mag.reshape(N, 4, 8, 4, 8).transpose(0, 1, 3, 2, 4).reshape(N, 16, 64)
    bin_cells = bin_idx.reshape(N, 4, 8, 4, 8).transpose(0, 1, 3, 2, 4).reshape(N, 16, 64)
    hog = np.zeros((N, 16, 8), dtype=np.float32)
    for b in range(8):
        hog[:, :, b] = (mag_cells * (bin_cells == b)).sum(axis=-1)
    view2 = hog.reshape(N, -1)
    return _normalize_views([view1, view2])


def _stratified_subsample(y: np.ndarray, max_total: int, seed: int = 42) -> np.ndarray:
    if len(y) <= max_total:
        return np.arange(len(y))
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    per_cls = max(1, max_total // len(classes))
    sel = []
    for c in classes:
        idx_c = np.where(y == c)[0]
        k = min(per_cls, len(idx_c))
        sel.append(rng.choice(idx_c, size=k, replace=False))
    sel = np.concatenate(sel)
    rng.shuffle(sel)
    return sel


def _load_cifar10_multiview(max_samples: int = 5000, seed: int = 42) -> Tuple[List[np.ndarray], np.ndarray]:
    batch_dir = os.path.join(DATA_DIR, "cifar-10-batches-py")
    imgs_list, labels_list = [], []
    for i in range(1, 6):
        with open(os.path.join(batch_dir, f"data_batch_{i}"), "rb") as f:
            batch = pickle.load(f, encoding="bytes")
        imgs_list.append(batch[b"data"])
        labels_list.append(np.array(batch[b"labels"], dtype=np.int64))
    all_imgs = np.concatenate(imgs_list, axis=0).reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    all_labels = np.concatenate(labels_list, axis=0)
    idx = _stratified_subsample(all_labels, max_samples, seed=seed)
    return _extract_2view_image_features(all_imgs[idx]), all_labels[idx]


def _load_cifar100_multiview(max_samples: int = 5000, seed: int = 42) -> Tuple[List[np.ndarray], np.ndarray]:
    """Load CIFAR-100 (20 coarse superclasses, standard MVC CIFAR-100 benchmark)."""
    c100_dir = os.path.join(DATA_DIR, "cifar-100-python")
    with open(os.path.join(c100_dir, "train"), "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    all_imgs = batch[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    all_labels = np.array(batch[b"coarse_labels"], dtype=np.int64)
    idx = _stratified_subsample(all_labels, max_samples, seed=seed)
    return _extract_2view_image_features(all_imgs[idx]), all_labels[idx]


def load_multiview_dataset(
    name: str, seed: int = 42
) -> Tuple[List[np.ndarray], np.ndarray, Optional[List[np.ndarray]]]:
    """Load real multi-view dataset.
    Supports the 6 paper datasets:
      Caltech-2V, CIFAR-10, Caltech101, CIFAR-100, YTF, CCV
    as well as MSRCv1, 3Sources, MNIST_USPS, ACM3025, CIFAR10_MV.
    """
    mcsf_data = os.path.join(BASE_DIR, "MCSF", "official_repo", "datasets")
    btgf_data = os.path.join(BASE_DIR, "BTGF", "official_repo", "dataset")

    if name == "Caltech-2V":
        d = sio.loadmat(os.path.join(DATA_DIR, "Caltech-2V.mat"))
        views = [_to_dense_float(d["X1"]), _to_dense_float(d["X2"])]
        y = np.squeeze(d["Y"]).astype(np.int64)
        _, y = np.unique(y, return_inverse=True)
        return _normalize_views(views), y, None

    if name in ("CIFAR-10", "CIFAR10_MV"):
        views, y = _load_cifar10_multiview(max_samples=5000, seed=seed)
        return views, y, None

    if name == "Caltech101":
        d = sio.loadmat(os.path.join(DATA_DIR, "2view-caltech101-8677sample.mat"))
        raw = d["X"][0]
        y = np.squeeze(d["gt"]).astype(np.int64)
        _, y = np.unique(y, return_inverse=True)
        N = len(y)
        views = []
        for v in raw:
            arr = _to_dense_float(v)
            if arr.shape[0] != N and arr.shape[1] == N:
                arr = arr.T
            views.append(arr)
        # Stratified 4000-sample cap only if needed? 8677x4096 fits easily on RTX 4090 (24GB), keep full 8677!
        return _normalize_views(views), y, None

    if name == "CIFAR-100":
        views, y = _load_cifar100_multiview(max_samples=5000, seed=seed)
        return views, y, None

    if name in ("YTF", "YTF50"):
        import h5py
        fpath = os.path.join(DATA_DIR, "YoutubeFace_sel.mat")
        with h5py.File(fpath, "r") as hf:
            y_raw = np.squeeze(hf["Y"][:]).astype(np.int64)
            _, y_all = np.unique(y_raw, return_inverse=True)
            idx = _stratified_subsample(y_all, max_total=6000, seed=seed)
            # Sort idx for fast HDF5 slicing, then shuffle consistently
            order = np.argsort(idx)
            idx_sorted = idx[order]
            refs = hf["X"][:].ravel()
            views = []
            for ref in refs:
                arr = np.asarray(hf[ref][:], dtype=np.float32)
                if arr.shape[0] == len(y_all):
                    sub = arr[idx_sorted]
                else:
                    sub = arr[:, idx_sorted].T
                views.append(sub)
            y_sub = y_all[idx_sorted]
            # Restore shuffled order
            rng = np.random.RandomState(seed)
            perm = rng.permutation(len(y_sub))
            views = [v[perm] for v in views]
            y_sub = y_sub[perm]
        return _normalize_views(views), y_sub, None

    if name == "CCV":
        d = sio.loadmat(os.path.join(DATA_DIR, "CCV.mat"))
        raw = d["X"][0]
        y = np.squeeze(d["Y"]).astype(np.int64)
        _, y = np.unique(y, return_inverse=True)
        N = len(y)
        views = []
        for v in raw:
            arr = _to_dense_float(v)
            if arr.shape[0] != N and arr.shape[1] == N:
                arr = arr.T
            views.append(arr)
        return _normalize_views(views), y, None

    if name == "MSRCv1":
        d = sio.loadmat(os.path.join(mcsf_data, "MSRCv1.mat"))
        raw = d["X"][0]
        views = [_to_dense_float(v) for v in raw]
        y = np.squeeze(d["Y"]).astype(np.int64)
        _, y = np.unique(y, return_inverse=True)
        return _normalize_views(views), y, None

    if name == "3Sources":
        d = sio.loadmat(os.path.join(mcsf_data, "3Sources.mat"))
        raw = d["X"][0]
        y = np.squeeze(d["gt"]).astype(np.int64)
        _, y = np.unique(y, return_inverse=True)
        N = len(y)
        views = []
        for v in raw:
            arr = _to_dense_float(v)
            if arr.shape[0] != N and arr.shape[1] == N:
                arr = arr.T
            views.append(arr)
        return _normalize_views(views), y, None

    if name == "MNIST_USPS":
        d = sio.loadmat(os.path.join(mcsf_data, "MNIST_USPS.mat"))
        raw = d["X"][0]
        y = np.squeeze(d["gt"]).astype(np.int64)
        _, y = np.unique(y, return_inverse=True)
        N = len(y)
        views = []
        for v in raw:
            arr = _to_dense_float(v)
            if arr.ndim > 2:
                arr = arr.reshape(N, -1)
            elif arr.shape[0] != N and arr.shape[1] == N:
                arr = arr.T
            views.append(arr)
        return _normalize_views(views), y, None

    if name == "ACM3025":
        d = sio.loadmat(os.path.join(btgf_data, "ACM3025.mat"))
        feat = _to_dense_float(d["feature"])
        y = np.argmax(d["label"], axis=1).astype(np.int64)
        adj1 = _to_dense_float(d["PAP"])
        adj2 = _to_dense_float(d["PLP"])
        return [feat.copy(), feat.copy()], y, [adj1, adj2]

    raise ValueError(f"Unknown dataset: {name}")


def build_knn_adjs(views: List[np.ndarray], k: int = 10) -> List[np.ndarray]:
    adjs = []
    for v in views:
        n_neighbors = min(k, max(2, v.shape[0] - 1))
        g = kneighbors_graph(v, n_neighbors=n_neighbors, mode="connectivity", include_self=False)
        a = g.toarray().astype(np.float32)
        a = np.maximum(a, a.T)
        adjs.append(a)
    return adjs


def evaluate_clustering(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute ACC, NMI, ARI in percentage, strictly rounded to 4 decimal places."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n_classes = int(max(y_true.max(), y_pred.max())) + 1
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    row_ind, col_ind = linear_sum_assignment(-cm)
    acc = cm[row_ind, col_ind].sum() / float(len(y_true))
    nmi = float(normalized_mutual_info_score(y_true, y_pred))
    ari = float(adjusted_rand_score(y_true, y_pred))
    return {
        "ACC": round(acc * 100.0, 4),
        "NMI": round(nmi * 100.0, 4),
        "ARI": round(ari * 100.0, 4),
    }


def kmeans_evaluate(embeddings: np.ndarray, y_true: np.ndarray, seed: int = 42) -> Tuple[Dict[str, float], np.ndarray]:
    n_clusters = int(len(np.unique(y_true)))
    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed)
    y_pred = km.fit_predict(embeddings)
    return evaluate_clustering(y_true, y_pred), y_pred


def save_results(out_dir: str, method: str, results: Dict, preds_map: Dict[str, np.ndarray]) -> str:
    os.makedirs(out_dir, exist_ok=True)
    for ds_name, pred in preds_map.items():
        np.save(os.path.join(out_dir, f"pred_{ds_name}.npy"), pred)
    path = os.path.join(out_dir, "results.json")
    payload = {"method": method, "decimal_places": 4, "results": results}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path
