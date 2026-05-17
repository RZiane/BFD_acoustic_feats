# Différences par rapport à BertForDeprel-master

Ce document liste exhaustivement ce qui change entre `BertForDeprel-master` et `BFD_acoustic_feats`. Les fichiers non listés sont copiés à l'identique.

---

## Fichiers modifiés

### `parser/utils/types.py`

**Ajouts :**
```python
ALL_PROSODIC_FEATURES = ["dur_norm", "pause_before", "pause_after", "position_rel"]
N_PROSODIC_FEATURES = len(ALL_PROSODIC_FEATURES)
```

**`ModelParams_T` :**
```python
# Champ ajouté
prosodic_features: List[str] = field(default_factory=list)
```
Le champ est sauvegardé dans `config.json` à chaque `model.save()` et rechargé au `from_model_path()`. Un modèle entraîné sans features produit un config avec `"prosodic_features": []`.

---

### `parser/utils/ud_dataset.py`

**Deux nouvelles fonctions :**

```python
def _parse_timecodes(misc: Dict) -> Tuple[Optional[float], Optional[float]]:
    """Lit les champs start/end du MISC CoNLL-U.
    Retourne (None, None) si absents ou non parsables."""

def _extract_prosodic_features(
    sentence_json: sentenceJson_T,
    active_features: List[str],
) -> List[List[float]]:
    """Retourne une matrice n_tokens × n_active_features.
    Tout zéro si aucun timecode (données écrites)."""
```

**`SequencePrediction_T` :**
```python
prosodic_features: List[List[float]]  # champ ajouté
```

**`SequencePredictionBatch_T` :**
```python
prosodic_features: Tensor  # shape (B, W, n_active_features)
```
Aussi ajouté aux méthodes `.to(device)` et `.pin_memory()`.

**`UDDataset.__init__` :**
```python
active_prosodic_features: List[str]  # paramètre ajouté
```
Passé à `_extract_prosodic_features()` lors de l'encodage de chaque phrase.

**`UDDataset.collate_predict` :**  
Construit le tenseur `prosodic_features` de shape `(B, max_words, n_prosodic)`, zéro-paddé. Quand `n_prosodic == 0`, émet `zeros(B, 0, 0)` sans aucun overhead.

---

### `parser/modules/PosAndDepRelParserHead.py`

**Paramètre ajouté au constructeur :**
```python
n_prosodic: int = 0
```

**Couche de projection ajoutée conditionnellement :**
```python
if n_prosodic > 0:
    self.prosodic_proj = Linear(n_prosodic, llm_output_size)
    self.prosodic_act = ReLU()
```

**Méthode `_inject_prosodic` ajoutée :**
```python
def _inject_prosodic(self, x: Tensor, batch: SequencePredictionBatch_T) -> Tensor:
    """Scatter les features projetées dans les positions word-initial."""
    pros = batch.prosodic_features          # (B, W, n_prosodic)
    proj = self.prosodic_act(self.prosodic_proj(pros))  # (B, W, hidden_size)
    delta = torch.zeros_like(x)
    tok_starts = batch.tok_starts_word.to(x.device)
    for b in range(B):
        word_positions = tok_starts[b].nonzero(as_tuple=True)[0]
        n_words = min(word_positions.shape[0], proj.shape[1])
        delta[b, word_positions[:n_words]] = proj[b, :n_words]
    return x + delta
```

**`forward` :**
- Les classifieurs POS/XPOS/FEATS/lemme sont appliqués sur `x` **avant** l'injection prosodique.
- L'injection est faite juste avant la down-projection et les biaffines.

**Ce qui ne change pas :** la tête biaffine (arcs + dépendances), la down-projection, les classifieurs POS — leur code est identique à l'original.

---

### `parser/modules/BertForDepRel.py`

**`__init__` :**
```python
prosodic_features: List[str]  # paramètre ajouté
self.prosodic_features = prosodic_features
self.n_prosodic = len(prosodic_features)
```

**`_activate` :** passe `n_prosodic=self.n_prosodic` à `PosAndDeprelParserHead`.

**`encode_dataset` :** passe `active_prosodic_features=self.prosodic_features` à `UDDataset`.

**`save` :** inclut `"prosodic_features": self.prosodic_features` dans `config.json`.

**Tous les constructeurs statiques** (`new_model`, `load_pretrained_for_finetuning`, `load_pretrained_for_retraining`, `load_single_pretrained_for_prediction`) acceptent et propagent `prosodic_features: List[str]`.

---

### `parser/cmds/train.py`

**Argument CLI ajouté :**
```python
subparser.add_argument(
    "--prosodic_features",
    nargs="*",
    default=[],
    choices=ALL_PROSODIC_FEATURES,
    metavar="FEAT",
    help="Prosodic features to use. Leave empty for baseline (condition A).",
)
```

Passé ensuite à tous les constructeurs `BertForDeprel.*` qui en ont besoin.

---

## Fichiers nouveaux (absents de BertForDeprel-master)

| Fichier | Contenu |
|---|---|
| `requirements.txt` | Dépendances pip sans Poetry |
| `CONTEXT.md` | Description du projet et protocole expérimental |
| `CHANGES.md` | Ce fichier |
| `benchmark.ipynb` | Notebook d'évaluation comparative des 4 conditions |

---

## Fichiers copiés à l'identique

- `parser/utils/annotation_schema.py`
- `parser/utils/chuliu_edmonds_utils.py`
- `parser/utils/gpu_utils.py`
- `parser/utils/lemma_script_utils.py`
- `parser/utils/load_data_utils.py`
- `parser/utils/os_utils.py`
- `parser/utils/scores_and_losses_utils.py`
- `parser/modules/BertForDepRelOutput.py`
- `parser/modules/FixedClassDeepBiAffineClassifier.py`
- `parser/cmds/cmd.py`
- `parser/cmds/predict.py`
- `run.py`

---

## Invariants de conception

- **Rétrocompatibilité zéro-feature** : quand `prosodic_features=[]`, le comportement est rigoureusement identique à l'original — aucune couche supplémentaire n'est instanciée, le tenseur prosodique est `zeros(B, 0, 0)`.
- **Masquage automatique** : les données sans timecodes produisent un vecteur zéro, ce qui neutralise l'injection prosodique pendant le pré-fine-tuning sur UD écrit.
- **POS textuels** : les classifieurs UPOS/XPOS/FEATS/lemme restent purement textuels (ils lisent les états LLM avant injection), seuls les arcs et étiquettes de dépendance reçoivent le signal prosodique.
