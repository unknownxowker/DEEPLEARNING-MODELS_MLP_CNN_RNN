# %% [markdown]
# # Partie III -- RNN, LSTM, GRU et Seq2Seq
# ## Modelisation de sequences sur donnees textuelles reelles
#
# Cette partie couvre deux taches sequentielles complementaires :
#
# **A. Modele de langage caractere par caractere -- Tiny Shakespeare**
# (~1,1 million de caracteres du theatre de Shakespeare). On compare un **RNN simple**,
# un **LSTM** et un **GRU** sur la prediction du caractere suivant, evalues par la
# **perplexite**, puis on genere du texte. Difficulte moyenne.
#
# **B. Traduction Seq2Seq -- normalisation de dates**
# On traduit des dates ecrites sous des formes humaines variees ("saturday 3 march 2001",
# "03/03/2001", "3 mar 2001") vers le format ISO standard "2001-03-03". Tache
# encodeur-decodeur evaluee par **accuracy exacte** et **score BLEU**, avec decodage
# glouton et beam search. Difficulte moyenne (alignement + reorganisation des champs).
#
# **Objectif** : maitriser RNN/LSTM/GRU, la perplexite, le BPTT, le gradient clipping,
# l'architecture encodeur-decodeur avec teacher forcing, et les strategies de decodage,
# le tout sur GPU Apple (MPS).

# %%
# === Imports et configuration ===
import os, time, math, random, urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs('../models',  exist_ok=True)
os.makedirs('../figures', exist_ok=True)
os.makedirs('../data',    exist_ok=True)

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

device = (
    'mps'  if torch.backends.mps.is_available() else
    'cuda' if torch.cuda.is_available() else
    'cpu'
)
print(f'Device : {device} | PyTorch : {torch.__version__}')

# %% [markdown]
# ## 1. Fondements theoriques
#
# ### 1.1 Modele de langage et regle de chaine
# Un modele de langage estime la probabilite d'une sequence (w_1, ..., w_T). Par la
# **regle de chaine** : P(w_1, ..., w_T) = prod_{t=1}^{T} P(w_t | w_1, ..., w_{t-1}).
# On entraine le reseau a predire chaque token a partir des precedents, en minimisant la
# log-vraisemblance negative (cross-entropy) : L = -1/T * sum_t log P(w_t | w_{<t}).
#
# ### 1.2 Perplexite
# PP(W) = exp(-1/T * sum_t log P(w_t | w_{<t})) = exp(L).
# Interpretation : nombre moyen de choix equiprobables que le modele hesite a chaque pas.
# - PP = 1 -> modele parfait ; PP = |V| -> modele aleatoire. Plus PP est faible, mieux c'est.
#
# ### 1.3 RNN simple
# h_t = tanh(W_h h_{t-1} + W_x x_t + b). Probleme : apres T multiplications par W_h, le
# gradient disparait (vanishing) ou explose (exploding).
#
# ### 1.4 LSTM
# Trois portes (forget f_t, input i_t, output o_t) et un **etat de cellule** c_t :
# c_t = f_t * c_{t-1} + i_t * g_t ; h_t = o_t * tanh(c_t).
# La connexion additive sur c_t agit comme une "autoroute" pour le gradient -> dependances
# longues mieux capturees.
#
# ### 1.5 GRU
# Deux portes (reset r_t, update z_t), un seul etat h_t :
# h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde. Version simplifiee du LSTM, moins de parametres.
#
# ### 1.6 BPTT et gradient clipping
# Le **BPTT** deplie le reseau sur T pas puis applique la retropropagation standard.
# Le **gradient clipping** borne la norme globale du gradient :
# si ||g|| > max_norm alors g <- g * max_norm / ||g||. Indispensable pour stabiliser les RNN.

# %% [markdown]
# # PARTIE A -- Modele de langage caractere par caractere (Tiny Shakespeare)

# %% [markdown]
# ## 2. Preparation des donnees textuelles (niveau caractere)
#
# Tokenisation au niveau **caractere** : le vocabulaire est l'ensemble des caracteres
# distincts du corpus. On decoupe le texte en sequences de longueur fixe ; la cible est
# la sequence decalee d'un caractere (prediction du caractere suivant).

# %%
SHAKESPEARE_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
text = urllib.request.urlopen(SHAKESPEARE_URL, timeout=60).read().decode('utf-8')

N_CHARS = 300000                      # sous-ensemble pour un entrainement rapide
text = text[:N_CHARS]
chars = sorted(set(text))
VOCAB = len(chars)
stoi = {c: i for i, c in enumerate(chars)}   # char -> index
itos = {i: c for c, i in stoi.items()}       # index -> char

print(f'Corpus utilise : {len(text):,} caracteres | Vocabulaire : {VOCAB} caracteres distincts')
print(f'Extrait :\n{text[:180]}')

# === Construction des sequences (input, target decale de 1) ===
SEQ_LEN = 100
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
# On forme des fenetres non chevauchantes de longueur SEQ_LEN+1
n_seq = (len(data) - 1) // SEQ_LEN
data = data[:n_seq * SEQ_LEN + 1]
inputs  = torch.stack([data[i*SEQ_LEN : i*SEQ_LEN + SEQ_LEN]       for i in range(n_seq)])
targets = torch.stack([data[i*SEQ_LEN + 1 : i*SEQ_LEN + SEQ_LEN+1] for i in range(n_seq)])

# Split train/val 90/10
n_train = int(0.9 * n_seq)
train_ds = TensorDataset(inputs[:n_train], targets[:n_train])
val_ds   = TensorDataset(inputs[n_train:], targets[n_train:])
BATCH = 64
lm_train = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
lm_val   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False)
print(f'Sequences : {n_seq} (train {n_train}, val {n_seq-n_train}) | longueur {SEQ_LEN}')

# %% [markdown]
# ## 3. Implementation des 3 modeles recurrents (RNN, LSTM, GRU)
#
# Architecture commune : Embedding -> couche recurrente -> projection lineaire vers le
# vocabulaire. Seul le type de cellule change, ce qui rend la comparaison equitable.

# %%
class CharLM(nn.Module):
    """Modele de langage caractere generique (RNN / LSTM / GRU selon `cell`).

    Parametres
    ----------
    vocab : int  -- taille du vocabulaire
    cell  : str  -- 'rnn', 'lstm' ou 'gru'
    embed : int  -- dimension des embeddings
    hidden: int  -- dimension de l'etat cache
    layers: int  -- nombre de couches recurrentes empilees
    """

    def __init__(self, vocab, cell='lstm', embed=64, hidden=256, layers=2, dropout=0.2):
        super().__init__()
        self.cell_type = cell
        self.emb = nn.Embedding(vocab, embed)
        rnn_cls = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}[cell]
        kw = dict(batch_first=True, num_layers=layers,
                  dropout=dropout if layers > 1 else 0.0)
        if cell == 'rnn':
            kw['nonlinearity'] = 'tanh'
        self.rnn = rnn_cls(embed, hidden, **kw)
        self.fc = nn.Linear(hidden, vocab)

    def forward(self, x, state=None):
        """Retourne les logits (B, T, V) et l'etat cache final."""
        out, state = self.rnn(self.emb(x), state)
        return self.fc(out), state


for c in ['rnn', 'lstm', 'gru']:
    n = sum(p.numel() for p in CharLM(VOCAB, cell=c).parameters())
    print(f'  {c.upper():4s} : {n:,} parametres')

# %% [markdown]
# ## 4. BPTT et illustration du gradient clipping
#
# Pour rendre l'explosion du gradient **visible**, on place volontairement un RNN simple
# dans des conditions defavorables : optimiseur **SGD** a fort taux d'apprentissage
# (lr=0.8), sur des sequences de longueur 100 (BPTT profond). On entraine 300 iterations
# **sans** puis **avec** clipping (max_norm=5), en enregistrant a chaque iteration la
# norme du gradient (avant clipping) et la valeur de la perte. Sans clipping, les normes
# explosent (pics tres au-dessus du seuil) et la perte devient instable ; avec clipping,
# l'entrainement reste stable.

# %%
def get_grad_norm(model):
    """Norme L2 globale du gradient sur tous les parametres."""
    return math.sqrt(sum(p.grad.data.norm(2).item()**2
                         for p in model.parameters() if p.grad is not None))


def clipping_demo(clip, n_iters=300, lr=0.8):
    """Entraine un RNN vanille par SGD a fort LR et enregistre, a chaque iteration, la
    norme du gradient (mesuree AVANT clipping) et la perte. clip=None desactive le clipping.

    Retour : (norms, losses).
    """
    torch.manual_seed(SEED)
    # RNN vanille SANS dropout : le dropout regulariserait et masquerait l'explosion.
    model = CharLM(VOCAB, cell='rnn', dropout=0.0).to(device)
    crit = nn.CrossEntropyLoss()
    opt = optim.SGD(model.parameters(), lr=lr)
    norms, losses, diverged = [], [], False
    while len(norms) < n_iters and not diverged:
        for xb, yb in lm_train:
            if len(norms) >= n_iters:
                break
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits, _ = model(xb)
            loss = crit(logits.reshape(-1, VOCAB), yb.reshape(-1))
            loss.backward()
            norms.append(get_grad_norm(model))
            losses.append(loss.item())
            if not math.isfinite(loss.item()):
                diverged = True
                break
            if clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
    return norms, losses


print('Demonstration du gradient clipping (RNN vanille, SGD lr=0.8)...')
norms_noclip, loss_noclip = clipping_demo(clip=None)
norms_clip,   loss_clip   = clipping_demo(clip=5.0)

print(f'Sans clipping : ||grad|| max = {max(norms_noclip):.1f}, '
      f'moyenne = {np.mean(norms_noclip):.2f}')
print(f'Avec clipping : ||grad|| max (avant clip) = {max(norms_clip):.1f}, '
      f'moyenne = {np.mean(norms_clip):.2f}')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
ax1.plot(norms_noclip, color='#e74c3c', alpha=0.85, label='Sans clipping')
ax1.plot(norms_clip,   color='#2ecc71', alpha=0.85, label='Avec clipping (max=5)')
ax1.axhline(5.0, color='black', ls='--', lw=1, label='Seuil max_norm=5')
ax1.set_yscale('log')
ax1.set_title('Norme du gradient (avant clipping) -- echelle log')
ax1.set_xlabel('Iteration'); ax1.set_ylabel('||grad||'); ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)
ax2.plot(loss_noclip, color='#e74c3c', alpha=0.85, label='Sans clipping')
ax2.plot(loss_clip,   color='#2ecc71', alpha=0.85, label='Avec clipping')
ax2.set_title('Perte d entrainement (stabilite)')
ax2.set_xlabel('Iteration'); ax2.set_ylabel('CrossEntropy'); ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)
plt.suptitle('Effet du gradient clipping (BPTT, RNN simple, SGD lr=0.8)', fontsize=13)
plt.tight_layout()
plt.savefig('../figures/rnn_grad_clipping.png', dpi=150, bbox_inches='tight')
plt.close()
print('Figure sauvegardee : rnn_grad_clipping.png')


def train_lm(model, loader, val_loader, epochs=8, lr=2e-3, clip=5.0, name='M', verbose=True):
    """Entraine un modele de langage (Adam) et retourne l'historique.

    clip : norme max du gradient (clipping). Retour : history {train_loss, val_ppl, time}.
    """
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=lr)
    hist = {'train_loss': [], 'val_ppl': [], 'time': []}

    for epoch in range(1, epochs + 1):
        t0 = time.time(); model.train(); total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits, _ = model(xb)
            loss = crit(logits.reshape(-1, VOCAB), yb.reshape(-1))
            loss.backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            total += loss.item()

        # Perplexite de validation
        model.eval(); vloss, nb = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits, _ = model(xb)
                vloss += crit(logits.reshape(-1, VOCAB), yb.reshape(-1)).item(); nb += 1
        val_ppl = math.exp(vloss / nb)
        hist['train_loss'].append(total / len(loader))
        hist['val_ppl'].append(val_ppl)
        hist['time'].append(time.time() - t0)
        if verbose:
            print(f'[{name}] Epoch {epoch:2d}/{epochs} | Loss {hist["train_loss"][-1]:.4f} | '
                  f'Val PPL {val_ppl:.2f} | {hist["time"][-1]:.1f}s')
    return hist

# %% [markdown]
# ## 5. Entrainement et comparaison RNN / LSTM / GRU

# %%
EPOCHS_LM = 8
lm_zoo = {'RNN': 'rnn', 'LSTM': 'lstm', 'GRU': 'gru'}
lm_hist, lm_models = {}, {}
for name, cell in lm_zoo.items():
    print(f'\nEntrainement {name} ({EPOCHS_LM} epoques)...')
    torch.manual_seed(SEED)
    m = CharLM(VOCAB, cell=cell).to(device)
    lm_hist[name] = train_lm(m, lm_train, lm_val, epochs=EPOCHS_LM, name=name)
    lm_models[name] = m
    torch.save(m.state_dict(), f'../models/charlm_{cell}.pth')

# === Tableau comparatif ===
print('\n' + '=' * 68)
print(f'{"Modele":<6} | {"Best PPL":>9} | {"Params":>10} | {"Temps/ep (s)":>13}')
print('=' * 68)
for name in lm_zoo:
    h = lm_hist[name]
    n = sum(p.numel() for p in lm_models[name].parameters())
    print(f'{name:<6} | {min(h["val_ppl"]):>9.2f} | {n:>10,} | {np.mean(h["time"]):>13.2f}')
print('=' * 68)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
colors = {'RNN': '#e74c3c', 'LSTM': '#3498db', 'GRU': '#2ecc71'}
for name in lm_zoo:
    ax1.plot(lm_hist[name]['train_loss'], color=colors[name], label=name)
    ax2.plot(lm_hist[name]['val_ppl'],   color=colors[name], label=name, marker='o')
ax1.set_title("Loss d'entrainement"); ax1.set_xlabel('Epoque'); ax1.legend(); ax1.grid(True, alpha=0.3)
ax2.set_title('Perplexite de validation'); ax2.set_xlabel('Epoque'); ax2.legend(); ax2.grid(True, alpha=0.3)
plt.suptitle('RNN vs LSTM vs GRU -- modele de langage (Tiny Shakespeare)', fontsize=13)
plt.tight_layout()
plt.savefig('../figures/rnn_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('Figure sauvegardee : rnn_comparison.png')

# %% [markdown]
# ## 5.b Generation de texte (echantillonnage avec temperature)

# %%
@torch.no_grad()
def generate(model, seed='ROMEO:', length=400, temperature=0.8):
    """Genere du texte caractere par caractere a partir d'une amorce.

    temperature < 1 -> plus conservateur ; > 1 -> plus aleatoire.
    """
    model.eval()
    idx = torch.tensor([[stoi.get(c, 0) for c in seed]], device=device)
    state, out = None, seed
    logits, state = model(idx, state)
    for _ in range(length):
        probs = F.softmax(logits[0, -1] / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1).item()
        out += itos[nxt]
        logits, state = model(torch.tensor([[nxt]], device=device), state)
    return out

best_lm_name = min(lm_zoo, key=lambda n: min(lm_hist[n]['val_ppl']))
print(f'Meilleur modele de langage : {best_lm_name} (PPL la plus faible)')
print('=' * 70)
print(generate(lm_models[best_lm_name], seed='ROMEO:', length=400, temperature=0.8))
print('=' * 70)

# %% [markdown]
# # PARTIE B -- Seq2Seq : normalisation de dates
#
# ## 6. Construction du dataset de dates

# %%
import datetime

MONTHS = ['january', 'february', 'march', 'april', 'may', 'june',
          'july', 'august', 'september', 'october', 'november', 'december']
WEEKDAYS = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']

def make_date_pair():
    """Genere une paire (date_humaine, date_iso 'YYYY-MM-DD') sous un format aleatoire."""
    d = datetime.date(random.randint(1970, 2025), random.randint(1, 12), 1)
    d += datetime.timedelta(days=random.randint(0, 27))   # jour valide 1-28
    iso = d.isoformat()
    mname, wname = MONTHS[d.month - 1], WEEKDAYS[d.weekday()]
    fmt = random.randint(0, 6)
    if   fmt == 0: src = f'{d.day} {mname} {d.year}'
    elif fmt == 1: src = f'{mname} {d.day}, {d.year}'
    elif fmt == 2: src = f'{d.day:02d}/{d.month:02d}/{d.year}'
    elif fmt == 3: src = f'{d.day:02d}-{d.month:02d}-{d.year}'
    elif fmt == 4: src = f'{wname} {d.day} {mname} {d.year}'
    elif fmt == 5: src = f'{mname[:3]} {d.day} {d.year}'
    else:          src = f'{d.day} {mname[:3]} {d.year}'
    return src.lower(), iso

N_DATES = 20000
pairs = [make_date_pair() for _ in range(N_DATES)]
print(f'Dataset : {N_DATES} paires. Exemples :')
for s, t in pairs[:8]:
    print(f'  "{s}"  ->  "{t}"')

# === Vocabulaires caractere + tokens speciaux ===
PAD, SOS, EOS = 0, 1, 2
SPECIALS = {'<PAD>': PAD, '<SOS>': SOS, '<EOS>': EOS}

def build_vocab(strings):
    """Vocabulaire caractere avec tokens speciaux PAD/SOS/EOS aux indices 0/1/2."""
    v = dict(SPECIALS)
    for c in sorted(set(''.join(strings))):
        v[c] = len(v)
    return v

src_strings = [p[0] for p in pairs]
tgt_strings = [p[1] for p in pairs]
src_v = build_vocab(src_strings)
tgt_v = build_vocab(tgt_strings)
src_i2c = {i: c for c, i in src_v.items()}
tgt_i2c = {i: c for c, i in tgt_v.items()}
MAX_S = max(len(s) for s in src_strings) + 1     # +1 pour EOS
MAX_T = max(len(s) for s in tgt_strings) + 2     # +2 pour SOS et EOS

def encode_src(s):
    ids = [src_v[c] for c in s] + [EOS]
    return ids + [PAD] * (MAX_S - len(ids))

def encode_tgt(s):
    ids = [SOS] + [tgt_v[c] for c in s] + [EOS]
    return ids + [PAD] * (MAX_T - len(ids))

Xs = torch.tensor([encode_src(s) for s in src_strings], dtype=torch.long)
Xt = torch.tensor([encode_tgt(s) for s in tgt_strings], dtype=torch.long)

SPLIT = 17000
s2s_tr = DataLoader(TensorDataset(Xs[:SPLIT], Xt[:SPLIT]), batch_size=128, shuffle=True)
test_s, test_t = Xs[SPLIT:], Xt[SPLIT:]
print(f'\nSrc vocab : {len(src_v)} | Tgt vocab : {len(tgt_v)} | MAX_S={MAX_S} MAX_T={MAX_T}')
print(f'Train : {SPLIT} | Test : {len(test_s)}')

# %% [markdown]
# ## 7. Architecture encodeur-decodeur (LSTM) avec teacher forcing

# %%
class Encoder(nn.Module):
    """Encodeur LSTM : compresse la sequence source en un etat de contexte (hn, cn)."""
    def __init__(self, vocab, embed, hidden, layers=1):
        super().__init__()
        self.emb = nn.Embedding(vocab, embed, padding_idx=PAD)
        self.lstm = nn.LSTM(embed, hidden, layers, batch_first=True)
    def forward(self, src):
        _, (hn, cn) = self.lstm(self.emb(src))
        return hn, cn


class Decoder(nn.Module):
    """Decodeur LSTM : genere la cible token par token a partir du contexte encodeur."""
    def __init__(self, vocab, embed, hidden, layers=1):
        super().__init__()
        self.emb = nn.Embedding(vocab, embed, padding_idx=PAD)
        self.lstm = nn.LSTM(embed, hidden, layers, batch_first=True)
        self.fc = nn.Linear(hidden, vocab)
    def forward(self, token, hn, cn):
        out, (hn, cn) = self.lstm(self.emb(token.unsqueeze(1)), (hn, cn))
        return self.fc(out.squeeze(1)), hn, cn


class Seq2Seq(nn.Module):
    """Modele Seq2Seq complet avec teacher forcing.

    tf_ratio : probabilite, a chaque pas du decodeur, d'utiliser le token reel (cible)
    plutot que le token predit. Un ratio decroissant pendant l'entrainement rapproche
    progressivement les conditions d'entrainement de celles de l'inference.
    """
    def __init__(self, encoder, decoder, tgt_vocab):
        super().__init__()
        self.encoder, self.decoder, self.tgt_vocab = encoder, decoder, tgt_vocab
    def forward(self, src, tgt, tf_ratio=0.5):
        B, T = tgt.shape
        outputs = torch.zeros(B, T, self.tgt_vocab, device=src.device)
        hn, cn = self.encoder(src)
        token = tgt[:, 0]                       # <SOS>
        for t in range(1, T):
            logits, hn, cn = self.decoder(token, hn, cn)
            outputs[:, t] = logits
            token = tgt[:, t] if random.random() < tf_ratio else logits.argmax(1)
        return outputs


EMB, HID = 64, 256
seq2seq = Seq2Seq(Encoder(len(src_v), EMB, HID),
                  Decoder(len(tgt_v), EMB, HID), len(tgt_v)).to(device)
print(f'Seq2Seq : {sum(p.numel() for p in seq2seq.parameters()):,} parametres')

# %%
def train_seq2seq(model, loader, epochs=20, lr=1e-3):
    """Entraine le Seq2Seq. Teacher forcing decroissant : tf = max(0.5, 1 - epoch/epochs).

    Perte : CrossEntropy avec ignore_index=PAD (les positions de padding ne sont pas
    penalisees). Gradient clipping a 1.0.
    """
    crit = nn.CrossEntropyLoss(ignore_index=PAD)
    opt = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.StepLR(opt, step_size=8, gamma=0.5)
    hist = {'loss': [], 'ppl': [], 'tf': []}
    for epoch in range(1, epochs + 1):
        model.train(); total = 0.0
        tf = max(0.5, 1.0 - epoch / epochs)     # ratio decroissant
        for src_b, tgt_b in loader:
            src_b, tgt_b = src_b.to(device), tgt_b.to(device)
            opt.zero_grad()
            out = model(src_b, tgt_b, tf_ratio=tf)
            loss = crit(out[:, 1:].reshape(-1, len(tgt_v)), tgt_b[:, 1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); total += loss.item()
        sched.step()
        avg = total / len(loader)
        hist['loss'].append(avg); hist['ppl'].append(math.exp(min(avg, 10))); hist['tf'].append(tf)
        if epoch % 4 == 0 or epoch == 1:
            print(f'Epoch {epoch:2d}/{epochs} | Loss {avg:.4f} | PPL {hist["ppl"][-1]:.2f} | tf={tf:.2f}')
    return hist

EPOCHS_S2S = 20
print(f'Entrainement Seq2Seq ({EPOCHS_S2S} epoques)...')
s2s_hist = train_seq2seq(seq2seq, s2s_tr, epochs=EPOCHS_S2S)
torch.save(seq2seq.state_dict(), '../models/seq2seq_dates.pth')

plt.figure(figsize=(8, 4))
plt.plot(s2s_hist['loss'], 'b-', lw=2, label='Loss')
plt.xlabel('Epoque'); plt.ylabel('Cross-Entropy'); plt.title("Entrainement Seq2Seq -- normalisation de dates")
plt.grid(True, alpha=0.3); plt.legend()
plt.tight_layout()
plt.savefig('../figures/seq2seq_training.png', dpi=150, bbox_inches='tight')
plt.close()
print('Figure sauvegardee : seq2seq_training.png')

# %% [markdown]
# ## 8. Strategies de decodage : glouton vs beam search
#
# - **Glouton (greedy)** : a chaque pas, on choisit le token le plus probable. Rapide,
#   mais myope (un mauvais choix initial n'est jamais corrige).
# - **Beam search** : on conserve les `beam_w` meilleures hypotheses partielles a chaque
#   pas. Explore un espace plus large -> meilleure qualite, cout ~ beam_w fois superieur.

# %%
@torch.no_grad()
def greedy_decode(model, src_idx, max_len=MAX_T):
    """Decodage glouton : token le plus probable a chaque pas."""
    model.eval()
    hn, cn = model.encoder(src_idx.unsqueeze(0).to(device))
    token, res = torch.tensor([SOS], device=device), []
    for _ in range(max_len):
        logits, hn, cn = model.decoder(token, hn, cn)
        nxt = logits.argmax(1).item()
        if nxt == EOS: break
        if nxt not in (SOS, PAD): res.append(tgt_i2c.get(nxt, '?'))
        token = torch.tensor([nxt], device=device)
    return ''.join(res)


@torch.no_grad()
def beam_search(model, src_idx, beam_w=3, max_len=MAX_T):
    """Beam search : conserve les beam_w meilleures hypotheses (somme des log-probas)."""
    model.eval()
    hn, cn = model.encoder(src_idx.unsqueeze(0).to(device))
    beams = [(0.0, [SOS], hn, cn)]          # (score, tokens, hn, cn)
    completed = []
    for _ in range(max_len):
        cand = []
        for score, toks, h, c in beams:
            if toks[-1] == EOS:
                completed.append((score, toks)); continue
            logits, nh, nc = model.decoder(torch.tensor([toks[-1]], device=device), h, c)
            logp = F.log_softmax(logits, -1).squeeze(0)
            tp, ti = logp.topk(beam_w)
            for lp, idx in zip(tp, ti):
                cand.append((score + lp.item(), toks + [idx.item()], nh, nc))
        if not cand: break
        cand.sort(key=lambda x: x[0], reverse=True)
        beams = cand[:beam_w]
    completed += [(s, t) for s, t, _, _ in beams]
    best = max(completed, key=lambda x: x[0])[1]
    return ''.join(tgt_i2c.get(i, '') for i in best if i not in (SOS, EOS, PAD))


def decode_src(idx):
    return ''.join(src_i2c.get(i, '') for i in idx.tolist() if i not in (SOS, EOS, PAD))

print(f'{"Source":<34} | {"Greedy":<12} | {"Beam(3)":<12} | {"Attendu":<12}')
print('-' * 78)
for i in range(15):
    s = decode_src(test_s[i])
    g = greedy_decode(seq2seq, test_s[i])
    b = beam_search(seq2seq, test_s[i], beam_w=3)
    ref = tgt_strings[SPLIT + i]
    print(f'{s:<34} | {g:<12} | {b:<12} | {ref:<12}')

# %% [markdown]
# ## 9. Evaluation : accuracy exacte et score BLEU

# %%
from collections import Counter

def bleu1(ref: str, hyp: str) -> float:
    """Score BLEU-1 (unigramme caractere) avec brevity penalty.

    BLEU-1 = BP * precision, avec precision = #caracteres correctement places (clippes)
    / len(hyp), et BP = exp(1 - len_ref/len_hyp) si hyp plus courte que ref, sinon 1.
    """
    if not hyp:
        return 0.0
    ref_c = Counter(ref)
    clip = sum(min(hyp.count(c), ref_c.get(c, 0)) for c in set(hyp))
    prec = clip / len(hyp)
    bp = math.exp(1 - len(ref)/len(hyp)) if len(hyp) < len(ref) else 1.0
    return bp * prec

N_EVAL = 1000
refs = [tgt_strings[SPLIT + i] for i in range(N_EVAL)]
greedy_preds = [greedy_decode(seq2seq, test_s[i]) for i in range(N_EVAL)]
beam_preds   = [beam_search(seq2seq, test_s[i], beam_w=3) for i in range(N_EVAL)]

acc_g = np.mean([r == h for r, h in zip(refs, greedy_preds)])
acc_b = np.mean([r == h for r, h in zip(refs, beam_preds)])
bleu_g = np.mean([bleu1(r, h) for r, h in zip(refs, greedy_preds)])
bleu_b = np.mean([bleu1(r, h) for r, h in zip(refs, beam_preds)])

print('=' * 54)
print(f'{"Strategie":<20} | {"Accuracy":>10} | {"BLEU-1":>8}')
print('=' * 54)
print(f'{"Glouton (greedy)":<20} | {acc_g*100:>9.2f}% | {bleu_g:>8.4f}')
print(f'{"Beam search (k=3)":<20} | {acc_b*100:>9.2f}% | {bleu_b:>8.4f}')
print('=' * 54)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
lbls, clrs = ['Glouton', 'Beam (k=3)'], ['#3498db', '#2ecc71']
b1 = ax1.bar(lbls, [acc_g*100, acc_b*100], color=clrs, edgecolor='black', width=0.5)
for b, v in zip(b1, [acc_g*100, acc_b*100]):
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.5, f'{v:.1f}%', ha='center', fontweight='bold')
ax1.set_title('Accuracy exacte'); ax1.set_ylim(0, 105)
b2 = ax2.bar(lbls, [bleu_g, bleu_b], color=clrs, edgecolor='black', width=0.5)
for b, v in zip(b2, [bleu_g, bleu_b]):
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f'{v:.3f}', ha='center', fontweight='bold')
ax2.set_title('Score BLEU-1'); ax2.set_ylim(0, 1.1)
plt.suptitle('Decodage glouton vs beam search -- Seq2Seq dates', fontsize=13)
plt.tight_layout()
plt.savefig('../figures/seq2seq_decoding.png', dpi=150, bbox_inches='tight')
plt.close()
print('Figure sauvegardee : seq2seq_decoding.png')

# %% [markdown]
# ## Question de synthese -- Partie III
#
# > **Dans quelle mesure les architectures recurrentes permettent-elles de modeliser
# > efficacement une sequence reelle, et comment justifier le passage d'un RNN simple vers
# > un LSTM/GRU puis vers un schema encodeur-decodeur pour une tache de generation ou de
# > traduction ?**
#
# ### Du RNN au LSTM/GRU
# Sur le modele de langage Tiny Shakespeare, le LSTM et le GRU atteignent une perplexite
# nettement inferieure a celle du RNN simple, et generent un texte plus coherent. Le RNN
# souffre du probleme de gradient (disparition / explosion) lors du BPTT sur de longues
# sequences ; le gradient clipping le stabilise (cf. partie 4) mais ne resout pas la
# memoire courte. Le LSTM (etat de cellule additif) et le GRU (portes reset/update)
# preservent l'information sur de plus longues distances -> meilleure modelisation.
#
# ### Du modele unidirectionnel au schema encodeur-decodeur
# Pour une tache **many-to-many a longueurs differentes** (date humaine -> ISO), un seul
# RNN ne suffit pas : il faut **decoupler** la lecture (encodeur) de la generation
# (decodeur). Le teacher forcing decroissant stabilise l'apprentissage tout en preparant
# le modele a l'inference autoregressive. Le beam search, en explorant plusieurs
# hypotheses, ameliore (ou egale) le decodage glouton, surtout quand le greedy commet une
# erreur precoce irrattrapable.
#
# ### Limites
# - **Goulot d'etranglement** : tout le contexte source est comprime dans un seul vecteur.
# - **Sequentialite** : peu parallelisable. Ces limites motivent l'**attention** (Bahdanau,
#   2015) puis les **Transformers** (Vaswani, 2017).

# %% [markdown]
# ## Question transversale finale
#
# > **Comment le deep learning adapte-t-il ses architectures a la structure des donnees --
# > tabulaire, image et sequentielle -- et pourquoi un meme paradigme d'apprentissage
# > supervise doit-il etre decline differemment selon la geometrie, la dependance locale,
# > la temporalite et la representation des donnees ?**
#
# Les trois parties partagent un **meme paradigme** : minimiser une perte par descente de
# gradient (forward -> loss -> backward -> step). Ce qui change, c'est le **biais inductif**
# encode dans l'architecture, choisi en fonction de la structure des donnees :
#
# - **Tabulaire (MLP)** : pas de geometrie ni d'ordre privilegie entre les variables ->
#   des couches **denses** (chaque feature connectee a tous les neurones) sont adaptees.
#   L'effort porte sur le pretraitement (encodage, normalisation).
# - **Image (CNN)** : forte **dependance locale** et invariance par translation -> la
#   **convolution** (localite + partage de poids) et le **pooling** exploitent la geometrie
#   2D avec peu de parametres.
# - **Sequence (RNN/LSTM/GRU, Seq2Seq)** : **temporalite** et longueur variable -> des
#   architectures **recurrentes** qui propagent un etat dans le temps, completees par le
#   schema encodeur-decodeur pour les transductions de longueur variable.
#
# Un MLP applique a une image exploserait en parametres et perdrait la structure spatiale ;
# un CNN sur du texte ignorerait la dependance a long terme ; un RNN sur du tabulaire
# inventerait un ordre inexistant. **La forme du modele doit epouser la forme des donnees** :
# c'est le principe directeur qui relie les trois parties de ce projet.

print('\n=== Notebook RNN/Seq2Seq termine avec succes ===')
