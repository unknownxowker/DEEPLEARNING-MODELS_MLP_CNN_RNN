# %% [markdown]
# # Partie I -- MLP et Ingenierie PyTorch
# ## Classification supervisee sur donnees tabulaires reelles
#
# **Dataset** : Adult / Census Income (UCI) -- ~48 842 individus decrits par 14 variables
# socio-economiques mixtes (numeriques + categorielles).
# **Tache** : Classification binaire -- predire si le revenu annuel depasse 50 000 $
# (`>50K` = classe 1) ou non (`<=50K` = classe 0).
# **Difficulte** : moyenne. Le dataset combine des variables heterogenes (age, education,
# profession, etat civil, pays...), contient des valeurs manquantes et un desequilibre
# de classes (~76 % / 24 %). Le plafond de performance d'un bon modele tabulaire
# se situe autour de 85-87 % d'accuracy.
#
# **Objectif pedagogique** : maitriser `nn.Module`, la gestion des parametres, l'encodage
# des variables categorielles (one-hot), les strategies d'initialisation, la
# sauvegarde / rechargement et l'evaluation complete d'un MLP, le tout sur GPU Apple (MPS).

# %%
# === Imports et configuration globale ===
# On regroupe ici toutes les dependances. matplotlib est force en backend 'Agg'
# (rendu hors-ecran) afin de pouvoir sauvegarder les figures sans interface graphique.
import os
import io
import urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

os.makedirs('../models',  exist_ok=True)
os.makedirs('../figures', exist_ok=True)
os.makedirs('../data',    exist_ok=True)

# === Reproductibilite ===
# Fixer les graines garantit que les tirages aleatoires (init des poids, shuffle,
# split) sont identiques d'une execution a l'autre.
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# === Selection du device ===
# Priorite a MPS (GPU Apple Silicon) comme demande, puis CUDA, puis CPU.
device = (
    'mps'  if torch.backends.mps.is_available() else
    'cuda' if torch.cuda.is_available() else
    'cpu'
)
print(f'Device utilise   : {device}')
print(f'PyTorch version  : {torch.__version__}')

# %% [markdown]
# ## 1. Concepts theoriques fondamentaux
#
# ### `nn.Module`
# Classe de base de tous les reseaux PyTorch. Elle enregistre automatiquement les
# sous-modules et les parametres entrainables, gere les modes `train()` / `eval()`,
# le deplacement sur device (`.to()`) et la serialisation. Toute architecture herite
# de `nn.Module` et implemente la methode `forward()`.
#
# ### Parametres (`parameters()`)
# Tenseurs avec `requires_grad=True`, suivis par le graphe de calcul autograd.
# Accessibles via `model.parameters()` (iterateur) ou `model.named_parameters()`
# (nom hierarchique + tenseur).
#
# ### Gradient
# Derivee partielle de la perte L par rapport a chaque parametre theta, calculee par
# retropropagation : grad_theta L. Stockee dans `param.grad` apres `loss.backward()`.
# L'optimiseur applique ensuite : theta <- theta - eta * grad_theta L.
#
# ### `state_dict()`
# Dictionnaire ordonne {nom : tenseur} contenant **tous** les parametres ET les buffers
# (ex. `running_mean` / `running_var` de BatchNorm). C'est l'objet sauvegarde / recharge
# par `torch.save` / `torch.load`.
#
# ### Device
# Materiel de calcul (CPU, CUDA, MPS). Le modele ET les donnees doivent resider sur le
# meme device, sinon PyTorch leve une erreur. On deplace avec `.to(device)`.
#
# ### Propagation avant (forward) et retropropagation (backward)
# - **Forward** : composition des transformations, y_hat = f_L o ... o f_1(x).
# - **Backward** : regle de chaine propageant les gradients de la perte vers chaque
#   parametre ; declenchee par `loss.backward()`.
#
# ### Role de chaque couche
# - **`nn.Linear`** : transformation affine y = W x + b (couche dense).
# - **`nn.ReLU`** : non-linearite max(0, x), indispensable pour depasser un modele lineaire.
# - **`nn.Dropout`** : desactive aleatoirement une fraction des neurones a l'entrainement
#   (regularisation, lutte contre le surapprentissage).
# - **`nn.BatchNorm1d`** : normalise les activations par mini-lot, stabilise et accelere
#   l'apprentissage.

# %% [markdown]
# ## 2. Preparation des donnees -- Adult / Census Income
#
# Etapes : chargement depuis l'URL publique UCI -> nettoyage des valeurs manquantes ->
# exploration / visualisation -> encodage one-hot des variables categorielles ->
# normalisation (fit sur train uniquement) -> split stratifie 60 / 20 / 20.

# %%
# === Chargement du dataset depuis l'URL publique UCI ===
# Le fichier adult.data n'a pas d'en-tete : on fournit donc les noms de colonnes.
# Les valeurs manquantes sont notees ' ?' (avec un espace) -> converties en NaN.
ADULT_URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data'
COLS = ['age', 'workclass', 'fnlwgt', 'education', 'education_num', 'marital_status',
        'occupation', 'relationship', 'race', 'sex', 'capital_gain', 'capital_loss',
        'hours_per_week', 'native_country', 'income']

raw = urllib.request.urlopen(ADULT_URL, timeout=60).read().decode('utf-8')
df = pd.read_csv(io.StringIO(raw), header=None, names=COLS,
                 sep=',', skipinitialspace=True, na_values='?')

print(f'Shape brut : {df.shape}  ({df.shape[0]} lignes, {df.shape[1]} colonnes)')
print(f'\nValeurs manquantes par colonne (non nulles) :')
print(df.isnull().sum()[df.isnull().sum() > 0])

# %%
# === Nettoyage ===
# 1. Suppression des lignes contenant au moins une valeur manquante (~7 % des lignes).
# 2. Suppression de colonnes redondantes / non informatives :
#    - 'education' est la version texte de 'education_num' (redondante) -> on garde le num.
#    - 'fnlwgt' est un poids d'echantillonnage du recensement, sans pouvoir predictif -> drop.
# 3. Encodage de la cible 'income' en 0 / 1.
df = df.dropna().drop(columns=['education', 'fnlwgt']).reset_index(drop=True)
df['income'] = (df['income'] == '>50K').astype(int)

CLASS_NAMES = ['<=50K', '>50K']
print(f'Shape apres nettoyage : {df.shape}')
print(f'\nDistribution de la cible :')
for i, name in enumerate(CLASS_NAMES):
    c = (df["income"] == i).sum()
    print(f'  Classe {i} ({name:6s}) : {c:6d}  ({c/len(df)*100:5.1f} %)')

# %%
# === Exploration et visualisation ===
# On trace : (a) la distribution de quelques variables numeriques, (b) le desequilibre
# de classes, (c) la matrice de correlation des variables numeriques.
num_cols = ['age', 'education_num', 'capital_gain', 'capital_loss', 'hours_per_week']

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

# (a) Distributions de 3 variables numeriques selon la classe
for ax, col in zip(axes[0], ['age', 'education_num', 'hours_per_week']):
    for cls, color in zip([0, 1], ['#3498db', '#e74c3c']):
        ax.hist(df[df['income'] == cls][col], bins=30, alpha=0.6,
                label=CLASS_NAMES[cls], color=color, density=True)
    ax.set_title(f'Distribution de "{col}"')
    ax.set_xlabel(col); ax.legend(fontsize=8)

# (b) Desequilibre de classes
counts = df['income'].value_counts().sort_index()
axes[1, 0].bar(CLASS_NAMES, counts.values, color=['#3498db', '#e74c3c'], edgecolor='black')
for i, v in enumerate(counts.values):
    axes[1, 0].text(i, v + 200, f'{v}\n({v/len(df)*100:.1f}%)', ha='center', fontweight='bold')
axes[1, 0].set_title('Desequilibre des classes')
axes[1, 0].set_ylabel('Effectif')

# (c) Matrice de correlation des variables numeriques (+ cible)
corr = df[num_cols + ['income']].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            ax=axes[1, 1], cbar_kws={'shrink': 0.7})
axes[1, 1].set_title('Correlation (numeriques + cible)')

# (d) Heures travaillees vs age, colore par classe (echantillon)
samp = df.sample(min(3000, len(df)), random_state=SEED)
axes[1, 2].scatter(samp['age'], samp['hours_per_week'], c=samp['income'],
                   cmap='coolwarm', alpha=0.3, s=10)
axes[1, 2].set_title('age vs hours_per_week (couleur = classe)')
axes[1, 2].set_xlabel('age'); axes[1, 2].set_ylabel('hours_per_week')

plt.suptitle('Exploration du dataset Adult Income', fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig('../figures/mlp_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print('Figure sauvegardee : mlp_eda.png')

# %%
# === Encodage one-hot des variables categorielles ===
# Les variables categorielles (workclass, occupation, pays...) ne peuvent pas etre
# fournies telles quelles a un reseau. On les transforme en colonnes binaires (one-hot).
# L'encodage one-hot est purement structurel : il ne provoque aucune fuite d'information
# (contrairement a la normalisation), on peut donc l'appliquer avant le split.
cat_cols = ['workclass', 'marital_status', 'occupation', 'relationship',
            'race', 'sex', 'native_country']

df_enc = pd.get_dummies(df, columns=cat_cols, drop_first=False)
X = df_enc.drop(columns=['income']).values.astype(np.float32)
y = df_enc['income'].values.astype(np.int64)

N_FEATURES = X.shape[1]
print(f'Nombre de variables numeriques  : {len(num_cols)}')
print(f'Nombre de variables categorielles : {len(cat_cols)}')
print(f'Dimension apres one-hot          : {N_FEATURES} features')

# %%
# === Split stratifie 60 / 20 / 20 ===
# La stratification preserve la proportion des classes dans chaque sous-ensemble.
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=SEED, stratify=y_temp
)  # 0.25 * 0.80 = 0.20 -> 60 / 20 / 20

print(f'Train : {len(X_train):5d} ({len(X_train)/len(X):.0%})  |  '
      f'Val : {len(X_val):5d} ({len(X_val)/len(X):.0%})  |  '
      f'Test : {len(X_test):5d} ({len(X_test)/len(X):.0%})')

# === Normalisation : StandardScaler fit UNIQUEMENT sur le train ===
# Fitter le scaler sur l'ensemble complet ferait fuiter de l'information du test
# vers l'entrainement. On apprend mu et sigma sur le train, puis on transforme tout.
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)


def make_loader(X_arr, y_arr, batch_size=256, shuffle=True):
    """Cree un DataLoader PyTorch a partir de tableaux numpy.

    Parametres
    ----------
    X_arr : np.ndarray (N, D)  -- features
    y_arr : np.ndarray (N,)    -- labels entiers
    batch_size : int           -- taille des mini-lots
    shuffle : bool             -- melange a chaque epoque (True pour le train)

    Retour : DataLoader iterable produisant des tuples (X_batch, y_batch).
    """
    ds = TensorDataset(
        torch.tensor(X_arr, dtype=torch.float32),
        torch.tensor(y_arr, dtype=torch.long)
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


BATCH_SIZE = 256
train_loader = make_loader(X_train_s, y_train, BATCH_SIZE, shuffle=True)
val_loader   = make_loader(X_val_s,   y_val,   BATCH_SIZE, shuffle=False)
test_loader  = make_loader(X_test_s,  y_test,  BATCH_SIZE, shuffle=False)
print('DataLoaders crees.')

# %% [markdown]
# ## 3. Deux implementations du MLP
#
# ### Version 1 -- `nn.Sequential`
# Empilement declaratif de couches. Simple, mais peu flexible (pas de branches).
#
# ### Version 2 -- classe personnalisee heritant de `nn.Module`
# Controle total de la structure via `forward()`, profondeur configurable, BatchNorm.

# %%
# === Hyperparametres d'architecture ===
HIDDEN_DIMS = [256, 128, 64]
N_CLASSES   = 2
DROPOUT     = 0.3

# === Version 1 : nn.Sequential ===
mlp_seq = nn.Sequential(
    nn.Linear(N_FEATURES, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(256, 128),        nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(128, 64),         nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(64, N_CLASSES)    # pas d'activation finale : CrossEntropyLoss applique softmax
).to(device)

print('=== MLP nn.Sequential ===')
print(mlp_seq)
print(f'\nTotal parametres : {sum(p.numel() for p in mlp_seq.parameters()):,}')


# %%
# === Version 2 : classe personnalisee ===
class MLP(nn.Module):
    """Perceptron multicouche configurable avec BatchNorm et Dropout.

    Parametres du constructeur
    --------------------------
    in_features : int  -- dimension d'entree (nombre de features apres one-hot)
    hidden_dims : list -- tailles des couches cachees, ex. [256, 128, 64]
    n_classes   : int  -- nombre de classes de sortie
    dropout     : float -- taux de dropout applique apres chaque couche cachee
    use_bn      : bool  -- inserer une BatchNorm1d apres chaque couche lineaire.
                          On le desactive pour la comparaison d'initialisations,
                          car BatchNorm renormalise les activations et masquerait
                          l'effet (pourtant reel) du choix d'initialisation.
    """

    def __init__(self, in_features: int, hidden_dims: list, n_classes: int,
                 dropout: float = 0.3, use_bn: bool = True):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))     # transformation affine y = Wx + b
            if use_bn:
                layers.append(nn.BatchNorm1d(h))  # normalisation par mini-lot
            layers.append(nn.ReLU())              # non-linearite max(0, x)
            layers.append(nn.Dropout(dropout))    # regularisation
            prev = h
        layers.append(nn.Linear(prev, n_classes))  # couche de sortie (logits bruts)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Propagation avant : passe x a travers toutes les couches empilees."""
        return self.net(x)


mlp_custom = MLP(N_FEATURES, HIDDEN_DIMS, N_CLASSES, DROPOUT).to(device)
print('=== MLP classe personnalisee ===')
print(mlp_custom)
print(f'\nTotal parametres : {sum(p.numel() for p in mlp_custom.parameters()):,}')

# %% [markdown]
# ## 4. Inspection des parametres
#
# On affiche `named_parameters()` (poids entrainables) puis `state_dict()` (parametres
# + buffers). Les dimensions confirment la trace : `[N_FEATURES -> 256 -> 128 -> 64 -> 2]`.

# %%
print('=' * 78)
print('named_parameters() -- nom | forme | requires_grad')
print('=' * 78)
for name, p in mlp_custom.named_parameters():
    print(f'  {name:28s} | {str(list(p.shape)):16s} | grad={p.requires_grad}')

print('\n' + '=' * 78)
print('state_dict() -- cles et buffers (BatchNorm running_mean / running_var)')
print('=' * 78)
for k, v in mlp_custom.state_dict().items():
    print(f'  {k:34s} | {str(list(v.shape)):16s} | {v.dtype}')

# %% [markdown]
# ## 5. Trois strategies d'initialisation
#
# | Strategie  | Formule                                              | Idee |
# |------------|------------------------------------------------------|------|
# | Gaussienne | w ~ N(0, sigma^2)                                    | simple, sigma a calibrer |
# | Constante  | w = c                                                | brise mal la symetrie |
# | Xavier     | w ~ U(-sqrt(6/(n_in+n_out)), +sqrt(6/(n_in+n_out)))  | variance stable entre couches |

# %%
def init_gaussienne(model: nn.Module, std: float = 0.01) -> None:
    """Initialisation gaussienne : poids ~ N(0, std^2), biais = 0.

    Si std est trop petit -> gradients qui s'eteignent ; trop grand -> activations
    qui explosent. Le reglage de std est donc delicat.
    """
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=std)
            nn.init.zeros_(m.bias)


def init_constante(model: nn.Module, val: float = 0.01) -> None:
    """Initialisation constante : tous les poids = val, biais = 0.

    Probleme majeur : tous les neurones d'une couche calculent la meme chose
    (symetrie parfaite), recoivent le meme gradient et restent identiques.
    """
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.constant_(m.weight, val)
            nn.init.zeros_(m.bias)


def init_xavier(model: nn.Module) -> None:
    """Initialisation Xavier (Glorot) uniforme.

    Maintient Var[w] = 2 / (fan_in + fan_out), ce qui stabilise la variance des
    activations a travers les couches et evite la disparition / explosion du gradient.
    """
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)


print("Fonctions d'initialisation definies.")


# %%
def train_model(model, train_loader, val_loader, epochs=60, lr=1e-3, verbose=True):
    """Boucle d'entrainement avec validation et suivi du meilleur etat.

    Parametres
    ----------
    model : nn.Module
    train_loader, val_loader : DataLoader
    epochs : int   -- nombre d'epoques
    lr : float     -- taux d'apprentissage (Adam)
    verbose : bool -- affichage periodique

    Retour : (history, best_state, best_val_acc)
      history     : dict {train_loss, val_loss, val_acc}
      best_state  : state_dict du meilleur modele (meilleure val_acc)
      best_val_acc: float
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=6, factor=0.5)

    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    best_val_acc, best_state = 0.0, None

    for epoch in range(1, epochs + 1):
        # --- Entrainement ---
        model.train()                       # active BatchNorm et Dropout
        total = 0.0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()           # remet les gradients a zero
            loss = criterion(model(Xb), yb) # forward + perte
            loss.backward()                 # retropropagation
            optimizer.step()                # mise a jour des poids
            total += loss.item()
        train_loss = total / len(train_loader)

        # --- Validation ---
        model.eval()                        # desactive BatchNorm/Dropout
        vloss, preds, truths = 0.0, [], []
        with torch.no_grad():               # pas de graphe de gradient
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                out = model(Xb)
                vloss += criterion(out, yb).item()
                preds.extend(out.argmax(1).cpu().tolist())
                truths.extend(yb.cpu().tolist())
        vloss /= len(val_loader)
        vacc = accuracy_score(truths, preds)
        scheduler.step(vloss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(vloss)
        history['val_acc'].append(vacc)

        if vacc > best_val_acc:
            best_val_acc = vacc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose and epoch % 15 == 0:
            print(f'Epoch {epoch:3d}/{epochs} | Train {train_loss:.4f} | '
                  f'Val {vloss:.4f} | ValAcc {vacc:.4f}')

    return history, best_state, best_val_acc


# %% [markdown]
# ### Comparaison des 3 strategies d'initialisation (40 epoques, **sans BatchNorm**)
#
# La comparaison est realisee sur un MLP **sans BatchNorm et sans Dropout**
# (`use_bn=False`, `dropout=0.0`). C'est essentiel : BatchNorm renormalise les activations
# (compensant l'echelle de l'init) et Dropout brise *stochastiquement* la symetrie des
# poids. Tant que l'un des deux est actif, meme une initialisation constante finit par
# converger, ce qui masque l'effet etudie. En les desactivant, l'initialisation devient
# le **seul** facteur differenciant. On retrouve alors le comportement attendu par la
# theorie : l'init **constante** sous-performe nettement -- tous les neurones d'une couche
# cachee restent identiques (symetrie jamais brisee dans les couches cachees), si bien que
# le reseau se comporte comme un modele a *un seul neurone effectif par couche cachee*.
# Seule la couche de sortie peut se differencier, ce qui suffit a depasser la classe
# majoritaire mais plafonne en dessous de Xavier / gaussienne, qui exploitent pleinement
# la largeur du reseau et convergent le mieux.

# %%
EPOCHS_INIT = 40
init_configs = [
    ('Gaussienne (sigma=0.01)', init_gaussienne),
    ('Constante (0.01)',        init_constante),
    ('Xavier uniforme',         init_xavier),
]

init_results, init_histories = {}, {}
for name, fn in init_configs:
    m = MLP(N_FEATURES, HIDDEN_DIMS, N_CLASSES, dropout=0.0, use_bn=False).to(device)
    fn(m)
    hist, _, best = train_model(m, train_loader, val_loader, epochs=EPOCHS_INIT, verbose=False)
    init_results[name], init_histories[name] = best, hist
    print(f'  {name:26s} -> Best Val Acc = {best:.4f}')

# === Figure comparative ===
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
colors = ['#e74c3c', '#f39c12', '#2ecc71']
bars = ax1.bar(list(init_results.keys()), list(init_results.values()),
               color=colors, edgecolor='black')
for b, v in zip(bars, init_results.values()):
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.003,
             f'{v:.4f}', ha='center', fontweight='bold')
ax1.set_ylim(0.5, 0.9); ax1.set_ylabel('Best Val Accuracy')
ax1.set_title('Accuracy de validation par initialisation')
ax1.tick_params(axis='x', rotation=12)

for (name, hist), c in zip(init_histories.items(), colors):
    ax2.plot(hist['val_acc'], label=name, color=c)
ax2.set_title("Courbes val_acc -- comparaison d'initialisation")
ax2.set_xlabel('Epoque'); ax2.set_ylabel('Accuracy')
ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('../figures/mlp_init_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('Figure sauvegardee : mlp_init_comparison.png')

# %% [markdown]
# ## 6. Entrainement du modele final (Xavier, 80 epoques)

# %%
EPOCHS_FINAL = 80
model_best = MLP(N_FEATURES, HIDDEN_DIMS, N_CLASSES, DROPOUT).to(device)
init_xavier(model_best)

print('Entrainement du modele final (Xavier, 80 epoques)...')
history, best_state, best_val_acc = train_model(
    model_best, train_loader, val_loader, epochs=EPOCHS_FINAL, verbose=True
)
print(f'\nMeilleure accuracy de validation : {best_val_acc:.4f}')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(history['train_loss'], label='Train Loss', color='#3498db')
ax1.plot(history['val_loss'],   label='Val Loss',   color='#e74c3c')
ax1.set_xlabel('Epoque'); ax1.set_ylabel('CrossEntropy Loss')
ax1.set_title('Courbes de perte'); ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(history['val_acc'], color='#2ecc71', label='Val Accuracy')
ax2.axhline(best_val_acc, color='red', linestyle='--', label=f'Best = {best_val_acc:.4f}')
ax2.set_xlabel('Epoque'); ax2.set_ylabel('Accuracy')
ax2.set_title('Accuracy de validation'); ax2.legend(); ax2.grid(True, alpha=0.3)

plt.suptitle("Courbes d'entrainement -- MLP Adult Income (Xavier)", fontsize=13)
plt.tight_layout()
plt.savefig('../figures/mlp_learning_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print('Figure sauvegardee : mlp_learning_curves.png')

# %% [markdown]
# ## 7. Sauvegarde et rechargement du meilleur modele
#
# On verifie que le modele recharge produit **exactement** les memes sorties que
# l'original (preuve que `state_dict` capture l'integralite de l'etat).

# %%
SAVE_PATH = '../models/best_mlp.pth'
torch.save(best_state, SAVE_PATH)
print(f'Meilleur modele sauvegarde -> {SAVE_PATH}')

# Modele de reference (charge le best_state en memoire)
model_best.load_state_dict(best_state)
model_best.eval()

# Modele recharge depuis le disque
model_loaded = MLP(N_FEATURES, HIDDEN_DIMS, N_CLASSES, DROPOUT).to(device)
model_loaded.load_state_dict(torch.load(SAVE_PATH, map_location=device))
model_loaded.eval()

# Verification d'identite sur un meme batch
xb, _ = next(iter(test_loader))
xb = xb.to(device)
with torch.no_grad():
    out_ref = model_best(xb)
    out_new = model_loaded(xb)
max_diff = (out_ref - out_new).abs().max().item()
print(f'Difference max entre modele original et recharge : {max_diff:.2e}')
print('-> Rechargement valide (sorties identiques).' if max_diff < 1e-6 else '-> ECART !')

# %%
# === Verification de coherence du device ===
# Le modele et les donnees doivent etre sur le meme device.
dummy = torch.randn(1, N_FEATURES).to(device)
with torch.no_grad():
    proba = torch.softmax(model_loaded(dummy), dim=1)
print(f'Param device : {next(model_loaded.parameters()).device} | '
      f'Input device : {dummy.device}')
print(f'Probabilites predites (exemple) : {proba.cpu().numpy().round(4)}')

# %% [markdown]
# ## 8. Evaluation finale sur le jeu de test

# %%
model_loaded.eval()
all_preds, all_truths = [], []
with torch.no_grad():
    for Xb, yb in test_loader:
        out = model_loaded(Xb.to(device))
        all_preds.extend(out.argmax(1).cpu().tolist())
        all_truths.extend(yb.tolist())

acc  = accuracy_score(all_truths, all_preds)
prec = precision_score(all_truths, all_preds, average='weighted')
rec  = recall_score(all_truths, all_preds, average='weighted')
f1   = f1_score(all_truths, all_preds, average='weighted')

print('=' * 52)
print(f'  Accuracy  : {acc:.4f}   ({acc*100:.2f} %)')
print(f'  Precision : {prec:.4f}  (weighted)')
print(f'  Recall    : {rec:.4f}  (weighted)')
print(f'  F1-Score  : {f1:.4f}  (weighted)')
print('=' * 52)
print('\nRapport de classification complet :')
print(classification_report(all_truths, all_preds, target_names=CLASS_NAMES))

# === Tableau comparatif des 3 initialisations (best val acc) ===
print('Tableau comparatif des initialisations (best val acc) :')
print(f'  {"Strategie":<26} | Best Val Acc')
print('  ' + '-' * 42)
for name, v in init_results.items():
    print(f'  {name:<26} | {v:.4f}')

# === Matrice de confusion ===
cm = confusion_matrix(all_truths, all_preds)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, linewidths=0.5)
plt.title(f'Matrice de confusion -- MLP Adult Income\n(Accuracy = {acc:.4f})')
plt.ylabel('Vrai label'); plt.xlabel('Predit')
plt.tight_layout()
plt.savefig('../figures/mlp_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print('Figure sauvegardee : mlp_confusion_matrix.png')

# %% [markdown]
# ## Question de synthese -- Partie I
#
# > **Dans quelle mesure un MLP bien parametre constitue-t-il une solution pertinente pour
# > la classification tabulaire sur un dataset reel, et quelles sont ses principales limites
# > au regard de la structure statistique des donnees etudiees ?**
#
# ### Pertinence du MLP sur Adult Income
#
# 1. **Approximateur universel** : selon le theoreme de Cybenko (1989), un MLP a couche
#    cachee suffisamment large approxime toute fonction continue. Notre architecture
#    `[N_FEATURES -> 256 -> 128 -> 64 -> 2]` atteint ~85 % d'accuracy de test, proche du
#    plafond connu de ce dataset, ce qui valide sa capacite pour une frontiere de decision
#    non lineaire entre profils socio-economiques.
#
# 2. **Gestion des variables mixtes** : l'encodage one-hot transforme les variables
#    categorielles (profession, etat civil, pays) en entree exploitable, et le
#    `StandardScaler` met les variables numeriques a la meme echelle. Ce pretraitement
#    est determinant : sans normalisation, des variables comme `capital_gain` (0-99999)
#    domineraient `education_num` (1-16).
#
# 3. **Robustesse de l'ingenierie** : BatchNorm + Dropout + weight decay + Adam +
#    ReduceLROnPlateau forment un pipeline stable ; l'initialisation Xavier converge
#    nettement mieux que les initialisations gaussienne faible et surtout constante.
#
# ### Limites au regard de la structure des donnees
#
# 1. **Desequilibre de classes** (~76 % / 24 %) : le recall de la classe `>50K` reste
#    inferieur a celui de la classe majoritaire ; l'accuracy globale masque cette
#    difficulte (a nuancer par le F1 weighted et la matrice de confusion).
#
# 2. **Invariance par permutation** : un MLP ne tire aucun parti de l'ordre des colonnes ;
#    il n'exploite pas non plus explicitement les interactions structurees entre variables,
#    la ou des modeles a base d'arbres (Gradient Boosting) sont souvent plus performants
#    sur le tabulaire.
#
# 3. **Interpretabilite** : contrairement a une regression logistique, le MLP n'offre pas
#    de coefficients directement lisibles ; expliquer une decision necessite des methodes
#    post-hoc (SHAP, permutation importance).

print('\n=== Notebook MLP termine avec succes ===')
