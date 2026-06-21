# Projet Deep Learning — MLP, CNN, RNN/LSTM/GRU & Seq2Seq

Projet de fin de module **Deep Learning** (EMSI Casablanca, 2025–2026).
Implementation **PyTorch**, execution sur **GPU Apple Silicon (MPS)**.

Le projet couvre trois familles de modeles, chacune adaptee a une structure de donnees,
avec a chaque fois : theorie → preparation des donnees → implementation → experimentation
→ analyse critique → question de synthese.

## Contenu

| Partie | Notebook | Dataset | Tache | Resultat principal |
|--------|----------|---------|-------|--------------------|
| I — MLP | `notebooks/01_mlp_pipeline.ipynb` | Adult / Census Income (UCI) | Classif. binaire tabulaire | **84,6 %** accuracy (test) |
| II — CNN | `notebooks/02_cnn_vision.ipynb` | CIFAR-10 | Classif. d'images RGB | **80,3 %** vs MLP 56,9 % |
| III — RNN/Seq2Seq | `notebooks/03_rnn_seq2seq.ipynb` | Tiny Shakespeare + dates | Modele de langage + traduction | GRU **PPL 4,40** ; Seq2Seq **100 %** |

Chaque notebook existe aussi en script `.py` apparie (format jupytext `# %%`).

## Rapport

- **`Rapport_Deep_Learning.docx`** — rapport detaille (format Word) documentant chaque bloc
  et chaque output reel, avec **table des matieres cliquable**, **table des figures**,
  paragraphes detailles, tableaux de resultats et figures integrees.

> A l'ouverture dans Word, accepter la mise a jour des champs (ou `Ctrl+A` puis `F9`)
> pour renseigner la table des matieres et la table des figures.

## Arborescence

```
notebooks/   3 notebooks (.ipynb executes + .py) + generateur du rapport
figures/     14 figures generees (PNG)
models/      modeles entraines (.pth)
data/        CIFAR-10 (format ImageFolder)
Rapport_Deep_Learning.docx
```

## Reproduction

```bash
# Dependances
pip install torch torchvision scikit-learn pandas seaborn matplotlib jupytext python-docx

# Executer un notebook (depuis le dossier notebooks/)
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_mlp_pipeline.ipynb

# Regenerer le rapport Word
python build_report.py     # produit ../Rapport_Deep_Learning.docx
```

Les datasets Adult Income et Tiny Shakespeare sont telecharges depuis des URL publiques ;
CIFAR-10 est lu depuis `data/cifar10/` (format ImageFolder).

## Points techniques couverts

- **MLP** : `nn.Sequential` vs classe `nn.Module`, inspection `named_parameters`/`state_dict`,
  3 initialisations (gaussienne / constante / Xavier), sauvegarde/rechargement, verification device.
- **CNN** : correlation 2D et pooling implementes a la main vs PyTorch, architecture LeNet
  enrichie (BatchNorm2d + Dropout), etude ablative, feature maps via `register_forward_hook`,
  comparaison MLP vs CNN.
- **Sequences** : RNN/LSTM/GRU compares par perplexite, illustration du gradient clipping (BPTT),
  encodeur-decodeur LSTM avec teacher forcing, decodage glouton vs beam search, score BLEU.
