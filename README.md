# Projet 6 : Génération et reconstruction 3D

Projet d'IA générative visuelle.

**Équipe :** Youness Bachar, El Mahdi Zahdal, Jamal Zarqane

## Objectif

1. **Génération 3D :** apprendre à générer des formes 3D (nuages de 2 048 points) à partir de ModelNet10 (chaises, canapés, tables).
2. **Reconstruction 3D :** reconstruire un objet réel photographié au smartphone avec Gaussian Splatting, puis réduire la taille du modèle et mesurer la vitesse de rendu.

Tout tourne sur Kaggle ou Google Colab avec au maximum 12 Go de VRAM.

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/` | Notebooks numérotés : données, baseline, modèle, évaluation, démo |
| `src/` | Code réutilisable |
| `configs/` | Paramètres des expériences |
| `data/` | Scripts de téléchargement et fiche des données (sans données lourdes) |
| `results/` | Figures, tableaux et exemples générés |
| `demo/` | Application de démonstration et vidéo |
| `report/` | Rapport final |
| `docs/` | Licences, fiche du modèle, réflexion éthique |

## Installation

```bash
git clone https://github.com/Younessba2017/projet6-generation-reconstruction-3d.git
cd projet6-generation-reconstruction-3d
pip install -r requirements.txt
```

## Lancement

```bash
# 1. Données de génération
python data/download_modelnet10.py
python -m src.data.prepare_modelnet --root data/raw/ModelNet10 --config configs/data.yaml
```

Les étapes suivantes (baseline, modèle génératif, Gaussian Splatting, compression, démo) seront ajoutées au fur et à mesure.

## Résultats principaux

*À compléter.*
