"""Convertit un sous-ensemble de ModelNet10 en nuages de points (.npz).

Exemple :
    python -m src.data.prepare_modelnet --root data/raw/ModelNet10 \
        --config configs/data.yaml
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from src.data.modelnet import off_to_pointcloud


def _convert(args):
    path, n_points, seed = args
    try:
        return off_to_pointcloud(path, n_points, seed)
    except Exception as e:  # fichier corrompu : on le signale et on l'ignore
        print(f"[ignoré] {path} : {e}")
        return None


def list_files(root, categories, split, max_per_class, rng):
    files, labels = [], []
    for label, cat in enumerate(categories):
        paths = sorted((Path(root) / cat / split).glob("*.off"))
        if max_per_class and len(paths) > max_per_class:
            paths = list(rng.choice(paths, size=max_per_class, replace=False))
        files += paths
        labels += [label] * len(paths)
    return files, np.array(labels)


def convert_all(files, labels, n_points, seed, workers):
    jobs = [(str(f), n_points, seed + i) for i, f in enumerate(files)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        clouds = list(tqdm(ex.map(_convert, jobs, chunksize=8), total=len(jobs)))
    keep = [i for i, c in enumerate(clouds) if c is not None]
    return np.stack([clouds[i] for i in keep]), labels[keep]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Dossier ModelNet10 décompressé")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    rng = np.random.default_rng(cfg["seed"])
    cats = cfg["categories"]

    tr_files, tr_labels = list_files(args.root, cats, "train", cfg["max_train_per_class"], rng)
    te_files, te_labels = list_files(args.root, cats, "test", None, rng)
    print(f"Train : {len(tr_files)} objets | Test : {len(te_files)} objets")

    x_tr, y_tr = convert_all(tr_files, tr_labels, cfg["n_points"], cfg["seed"], args.workers)
    x_te, y_te = convert_all(te_files, te_labels, cfg["n_points"], cfg["seed"] + 100000, args.workers)

    # Validation : on prend une partie du train
    perm = rng.permutation(len(x_tr))
    n_val = int(cfg["val_ratio"] * len(x_tr))
    val, tr = perm[:n_val], perm[n_val:]

    out = Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        train_points=x_tr[tr], train_labels=y_tr[tr],
        val_points=x_tr[val], val_labels=y_tr[val],
        test_points=x_te, test_labels=y_te,
        categories=np.array(cats),
    )
    print(f"Enregistré : {out}  (train {len(tr)}, val {n_val}, test {len(x_te)})")


if __name__ == "__main__":
    main()
