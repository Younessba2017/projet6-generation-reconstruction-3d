# Fiche des données

Les données ne sont pas stockées dans Git. Elles sont téléchargées ou générées par des scripts.

## 1. ModelNet10 (génération 3D)

- **Source :** Princeton ModelNet, https://modelnet.cs.princeton.edu/
- **Contenu :** maillages CAO (.off) de 10 catégories d'objets.
- **Utilisé :** 3 catégories (`chair`, `sofa`, `table`), au maximum 600 objets d'entraînement par catégorie, ainsi que le jeu de test officiel.
- **Préparation :** 2 048 points échantillonnés sur la surface de chaque objet (proportionnellement à l'aire des triangles), centrés et mis à l'échelle dans la sphère unité. 10 % du train est gardé pour la validation.
- **Licence :** usage académique et recherche. Citer Wu et al., *3D ShapeNets*, CVPR 2015.

```bash
python data/download_modelnet10.py
python -m src.data.prepare_modelnet --root data/raw/ModelNet10 --config configs/data.yaml
```

Résultat : `data/processed/modelnet10_2048.npz`

## 2. Photos de l'équipe (reconstruction 3D)

- **Contenu :** 60 à 100 photos d'un objet immobile, prises au smartphone par l'équipe.
- **Conditions :** bonne lumière, fond simple, objet mat, sans personne visible.
- **Licence :** photos réalisées par l'équipe.
- **Stockage :** hors Git (Google Drive ou dataset Kaggle privé).
