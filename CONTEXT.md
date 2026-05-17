# BFD_acoustic_feats — Description du projet

## Objectif

Tester si des features prosodiques simples (durée, pauses, position relative) extraites des timecodes CTC améliorent le parsing en dépendances sur le créole haïtien oral.

Le cas test principal est le token *yo* (déterminant vs pronom), dont la durée diffère d'un facteur ~2 à la médiane (200 ms vs 100 ms, d de Cohen = 0.54) selon Govain & Schang 2025.

---

## Données

| Rôle | Contenu |
|---|---|
| Pré-fine-tuning | Treebanks UD haïtien (écrit), **sans** timecodes |
| Fine-tuning | 100 énoncés oraux gold (CoNLL-U avec timecodes MISC) |
| Évaluation | 100 énoncés oraux gold distincts, fixés avant toute expé |

Les 100+100 splits sont figés **avant** de lancer les expériences.

---

## Features prosodiques

Extraites des champs `start` / `end` de la colonne MISC de chaque token CoNLL-U :

| Nom | Calcul |
|---|---|
| `dur_norm` | `(end − start) / dur_syll_moy_enonce` |
| `pause_before` | `start_i − end_{i−1}` (0 pour le premier token) |
| `pause_after` | `start_{i+1} − end_i` (0 pour le dernier token) |
| `position_rel` | `i / n` (position 0-based / nombre de tokens) |

La durée syllabique moyenne de l'énoncé est estimée comme `durée_enonce / n_tokens`.

Quand les timecodes sont absents (données écrites), toutes les features valent 0.0 — le modèle apprend à ne pas en dépendre.

---

## Conditions expérimentales

| # | Condition | Features actives | Commande `--prosodic_features` |
|---|---|---|---|
| A | Baseline | aucune | *(omettre l'argument)* |
| B | Durée seule | `dur_norm` | `dur_norm` |
| C | Durée + pauses | `dur_norm`, `pause_before`, `pause_after` | `dur_norm pause_before pause_after` |
| D | Toutes | `dur_norm`, `pause_before`, `pause_after`, `position_rel` | `dur_norm pause_before pause_after position_rel` |

---

## Protocole d'entraînement en deux phases

### Phase 1 — pré-fine-tuning sur UD écrit (features masquées)

```bash
python -m BFD_acoustic_feats.run train \
    --new_model_path models/phase1_baseline \
    --embedding_type xlm-roberta-large \
    --ftrain /data/ud_written/ \
    --max_epoch 15 \
    --patience 3 \
    --gpu_ids 0
```

*(Ne pas passer `--prosodic_features` : le modèle est entraîné sans features, ce qui est correct car les données écrites n'ont pas de timecodes.)*

### Phase 2 — fine-tuning sur oral (features activées selon la condition)

**Condition A (baseline) :**
```bash
python -m BFD_acoustic_feats.run train \
    --new_model_path models/cond_A \
    --pretrained_path models/phase1_baseline \
    --ftrain /data/oral_train_100.conllu \
    --ftest /data/oral_test_100.conllu \
    --max_epoch 30 --patience 5 --gpu_ids 0
```

**Condition B :**
```bash
python -m BFD_acoustic_feats.run train \
    --new_model_path models/cond_B \
    --pretrained_path models/phase1_baseline \
    --ftrain /data/oral_train_100.conllu \
    --ftest /data/oral_test_100.conllu \
    --prosodic_features dur_norm \
    --max_epoch 30 --patience 5 --gpu_ids 0
```

**Condition C :**
```bash
python -m BFD_acoustic_feats.run train \
    --new_model_path models/cond_C \
    --pretrained_path models/phase1_baseline \
    --ftrain /data/oral_train_100.conllu \
    --ftest /data/oral_test_100.conllu \
    --prosodic_features dur_norm pause_before pause_after \
    --max_epoch 30 --patience 5 --gpu_ids 0
```

**Condition D :**
```bash
python -m BFD_acoustic_feats.run train \
    --new_model_path models/cond_D \
    --pretrained_path models/phase1_baseline \
    --ftrain /data/oral_train_100.conllu \
    --ftest /data/oral_test_100.conllu \
    --prosodic_features dur_norm pause_before pause_after position_rel \
    --max_epoch 30 --patience 5 --gpu_ids 0
```

### Prédiction

```bash
python -m BFD_acoustic_feats.run predict \
    --model_path models/cond_C \
    --inpath /data/oral_test_100.conllu \
    --outpath /data/predictions/cond_C/ \
    --overwrite
```

Les features prosodiques actives sont lues automatiquement depuis le `config.json` du modèle sauvegardé.

---

## Architecture du modèle

```
XLM-RoBERTa (frozen sauf adaptateurs Pfeiffer, reduction_factor=4, gelu)
        ↓
représentations subword  (B, T, hidden_size)
        ⊕  [injection prosodique aux positions word-initial uniquement]
             Linear(n_prosodic → hidden_size) + ReLU
        ↓
représentations augmentées  (B, T, hidden_size)
        ↓ Linear(hidden_size → hidden_size/4)
tête biaffine arcs   →  scores de tête  (Dozat & Manning 2016)
tête biaffine labels →  scores de dépendance
        ↓
Chu-Liu/Edmonds  →  arbre de dépendances valid

[Sur les représentations BRUTES (avant injection prosodique) :]
Linear → UPOS, XPOS, FEATS, lemme
```

Les classifieurs POS/feats/lemme utilisent les représentations **avant** l'injection prosodique — ils restent purement textuels.

---

## Métriques d'évaluation

- **UAS** : Unlabeled Attachment Score
- **LAS** : Labeled Attachment Score (principal)
- **LAS_chuliu** : LAS après décodage Chu-Liu/Edmonds (utilisé pour sauvegarder le meilleur modèle)
- Analyse qualitative sur *yo* (det vs pron) : rappel, précision par classe

---

## Structure des fichiers

```
BFD_acoustic_feats/
├── requirements.txt
├── CONTEXT.md               ← ce fichier
├── CHANGES.md               ← diff par rapport à BertForDeprel-master
├── benchmark.ipynb          ← notebook d'évaluation comparative
└── BFD_acoustic_feats/
    ├── run.py
    └── parser/
        ├── cmds/
        │   ├── train.py     ← +--prosodic_features CLI arg
        │   └── predict.py
        ├── modules/
        │   ├── BertForDepRel.py           ← +prosodic_features propagé partout
        │   └── PosAndDepRelParserHead.py  ← +_inject_prosodic()
        └── utils/
            ├── types.py        ← +ALL_PROSODIC_FEATURES, ModelParams_T.prosodic_features
            └── ud_dataset.py   ← +_parse_timecodes(), +_extract_prosodic_features()
```
