"""Lecture des maillages ModelNet10 (.off) et conversion en nuages de points."""

from pathlib import Path

import numpy as np


def read_off(path):
    """Lit un fichier .off et renvoie (sommets, faces triangulées).

    Certains fichiers ModelNet ont l'en-tête collé aux nombres
    (ex. "OFF490 518 0"), on gère ce cas.
    """
    tokens = Path(path).read_text().split()
    if tokens[0] == "OFF":
        i = 1
    elif tokens[0].startswith("OFF"):
        tokens[0] = tokens[0][3:]
        i = 0
    else:
        raise ValueError(f"En-tête OFF invalide : {path}")

    nv, nf = int(tokens[i]), int(tokens[i + 1])
    i += 3
    verts = np.array(tokens[i:i + 3 * nv], dtype=np.float64).reshape(nv, 3)
    i += 3 * nv

    rest = tokens[i:]
    # Cas le plus fréquent : uniquement des triangles "3 a b c"
    if len(rest) >= 4 * nf and all(t == "3" for t in rest[0:4 * nf:4]):
        faces = np.array(rest[:4 * nf], dtype=np.int64).reshape(nf, 4)[:, 1:]
        return verts, faces

    # Cas général : polygones à n sommets, découpés en triangles
    faces = []
    for _ in range(nf):
        n = int(rest[0])
        ids = [int(t) for t in rest[1:1 + n]]
        rest = rest[1 + n:]
        for k in range(1, n - 1):
            faces.append([ids[0], ids[k], ids[k + 1]])
    return verts, np.array(faces, dtype=np.int64)


def sample_points(verts, faces, n_points, rng):
    """Échantillonne n_points sur la surface, proportionnellement à l'aire des triangles."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    areas = areas / areas.sum()
    idx = rng.choice(len(faces), size=n_points, p=areas)

    u, v = rng.random(n_points), rng.random(n_points)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])
    return pts


def normalize(points):
    """Centre le nuage et le met à l'échelle dans la sphère unité."""
    points = points - points.mean(axis=0)
    return points / np.linalg.norm(points, axis=1).max()


def off_to_pointcloud(path, n_points=2048, seed=0):
    rng = np.random.default_rng(seed)
    verts, faces = read_off(path)
    return normalize(sample_points(verts, faces, n_points, rng)).astype(np.float32)
