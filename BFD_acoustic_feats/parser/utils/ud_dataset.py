import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Self, Tuple, TypeVar

import torch
from conllup.conllup import _featuresConllToJson, sentenceJson_T
from torch import Tensor, tensor
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast

from .annotation_schema import DUMMY_ID, AnnotationSchema_T
from .lemma_script_utils import apply_lemma_rule
from .load_data_utils import CONLLU_BLANK
from .types import ALL_PROSODIC_FEATURES

CopyOption = Literal["NONE", "EXISTING", "ALL"]

PROSODIC_PAD = 0.0


@dataclass
class PartialPredictionConfig:
    keep_upos: CopyOption = "NONE"
    keep_xpos: CopyOption = "NONE"
    keep_heads: CopyOption = "NONE"
    keep_deprels: CopyOption = "NONE"
    keep_feats: CopyOption = "NONE"
    keep_lemmas: CopyOption = "NONE"


def _parse_timecodes(misc: Dict) -> Tuple[Optional[float], Optional[float]]:
    """Extract start/end timecodes (in seconds) from a token's MISC dict.

    CoNLL-U MISC field is parsed by conllup as a dict. We expect keys
    'start' and 'end' (string values from CTC alignment, e.g. '0.42').
    Returns (None, None) if the keys are absent or unparseable.
    """
    try:
        start = float(misc.get("start") or misc.get("Start") or "")
        end = float(misc.get("end") or misc.get("End") or "")
        return start, end
    except (ValueError, TypeError):
        return None, None


def _extract_prosodic_features(
    sentence_json: sentenceJson_T,
    active_features: List[str],
) -> List[List[float]]:
    """Compute prosodic feature vectors for each token in the sentence.

    Returns a list of length n_tokens, each element being a list of
    len(active_features) floats. When timecodes are absent (pre-fine-tuning
    on written UD), all values are 0.0 — the model learns to ignore them.

    Features (subset of ALL_PROSODIC_FEATURES selectable via active_features):
      dur_norm     : token duration / mean syllabic duration of the utterance
      pause_before : silence gap before this token (0 for first token)
      pause_after  : silence gap after this token (0 for last token)
      position_rel : token index / n_tokens  (0-based index / n)
    """
    if not active_features:
        return []

    tokens = [
        t
        for t in sentence_json["treeJson"]["nodesJson"].values()
        if isinstance(t["ID"], str)
    ]
    n = len(tokens)
    if n == 0:
        return []

    timecodes = [_parse_timecodes(t.get("MISC") or {}) for t in tokens]
    starts = [tc[0] for tc in timecodes]
    ends = [tc[1] for tc in timecodes]

    have_timecodes = all(s is not None and e is not None for s, e in timecodes)

    feature_matrix: List[List[float]] = []

    if have_timecodes:
        utterance_duration = ends[-1] - starts[0]  # type: ignore[operator]
        mean_syll_dur = utterance_duration / n if n > 0 else 1.0

    for i in range(n):
        vec: List[float] = []
        for feat_name in active_features:
            if not have_timecodes:
                vec.append(0.0)
                continue

            s_i: float = starts[i]  # type: ignore[assignment]
            e_i: float = ends[i]  # type: ignore[assignment]

            if feat_name == "dur_norm":
                dur = e_i - s_i
                vec.append(dur / mean_syll_dur if mean_syll_dur > 0 else 0.0)

            elif feat_name == "pause_before":
                if i == 0:
                    vec.append(0.0)
                else:
                    e_prev: float = ends[i - 1]  # type: ignore[assignment]
                    vec.append(max(0.0, s_i - e_prev))

            elif feat_name == "pause_after":
                if i == n - 1:
                    vec.append(0.0)
                else:
                    s_next: float = starts[i + 1]  # type: ignore[assignment]
                    vec.append(max(0.0, s_next - e_i))

            elif feat_name == "position_rel":
                vec.append(i / n)

            else:
                raise ValueError(
                    f"Unknown prosodic feature '{feat_name}'. "
                    f"Valid features: {ALL_PROSODIC_FEATURES}"
                )
        feature_matrix.append(vec)

    return feature_matrix


@dataclass
class SequencePrediction_T:
    idx: int
    sentence_json: sentenceJson_T
    sequence_token_ids: List[int]
    tok_starts_word: List[bool]
    idx_converter: List[int]
    tokens_len: List[int]
    # Prosodic feature vector per word (n_words × n_active_features).
    # Empty list when no prosodic features are used.
    prosodic_features: List[List[float]]


Sequence_T = TypeVar("Sequence_T", bound=SequencePrediction_T)


@dataclass
class SequencePredictionBatch_T:
    idx: Tensor
    sequence_token_ids: Tensor
    attn_masks: Tensor
    tok_starts_word: Tensor
    idx_converter: Tensor
    max_sentence_length: int
    # (B, W, n_active_features) — zeros when no prosodic features used.
    prosodic_features: Tensor

    def to(self, device: torch.device) -> Self:
        return SequencePredictionBatch_T(
            idx=self.idx,
            sequence_token_ids=self.sequence_token_ids.to(device),
            attn_masks=self.attn_masks.to(device),
            tok_starts_word=self.tok_starts_word,
            idx_converter=self.idx_converter,
            max_sentence_length=self.max_sentence_length,
            prosodic_features=self.prosodic_features.to(device),
        )

    def pin_memory(self):
        self.idx = self.idx.pin_memory()
        self.sequence_token_ids = self.sequence_token_ids.pin_memory()
        self.attn_masks = self.attn_masks.pin_memory()
        self.tok_starts_word = self.tok_starts_word.pin_memory()
        self.idx_converter = self.idx_converter.pin_memory()
        self.prosodic_features = self.prosodic_features.pin_memory()
        return self


@dataclass
class SequenceTrainingBatch_T(SequencePredictionBatch_T):
    uposs: Tensor
    xposs: Tensor
    heads: Tensor
    deprels: Tensor
    feats: Tensor
    lemma_scripts: Tensor

    def __init__(
        self,
        pred_data: SequencePredictionBatch_T,
        uposs: Tensor,
        xposs: Tensor,
        heads: Tensor,
        deprels: Tensor,
        feats: Tensor,
        lemma_scripts: Tensor,
    ):
        super().__init__(**pred_data.__dict__)
        self.uposs = uposs
        self.xposs = xposs
        self.heads = heads
        self.deprels = deprels
        self.feats = feats
        self.lemma_scripts = lemma_scripts

    def to(self, device: torch.device):
        return SequenceTrainingBatch_T(
            pred_data=super().to(device),
            heads=self.heads.to(device),
            deprels=self.deprels.to(device),
            uposs=self.uposs.to(device),
            xposs=self.xposs.to(device),
            feats=self.feats.to(device),
            lemma_scripts=self.lemma_scripts.to(device),
        )

    def pin_memory(self):
        super().pin_memory()
        self.heads = self.heads.pin_memory()
        self.deprels = self.deprels.pin_memory()
        self.uposs = self.uposs.pin_memory()
        self.xposs = self.xposs.pin_memory()
        self.feats = self.feats.pin_memory()
        self.lemma_scripts = self.lemma_scripts.pin_memory()
        return self


class SequenceTraining_T(SequencePrediction_T):
    uposs: List[int]
    xposs: List[int]
    heads: List[int]
    deprels: List[int]
    feats: List[int]
    lemma_scripts: List[int]

    def __init__(
        self,
        pred_data: SequencePrediction_T,
        uposs: List[int],
        xposs: List[int],
        heads: List[int],
        deprels: List[int],
        feats: List[int],
        lemma_scripts: List[int],
    ):
        super().__init__(**pred_data.__dict__)
        self.uposs = uposs
        self.xposs = xposs
        self.heads = heads
        self.deprels = deprels
        self.feats = feats
        self.lemma_scripts = lemma_scripts


class UDDataset(Dataset[SequenceTraining_T]):
    """Universal Dependency dataset with optional prosodic features."""

    def __init__(
        self,
        sentences: Iterable[sentenceJson_T],
        annotation_schema: AnnotationSchema_T,
        embedding_type: str,
        max_position_embeddings: int,
        active_prosodic_features: List[str],
    ):
        self.annotation_schema = annotation_schema
        self.max_position_embeddings = max_position_embeddings
        self.active_prosodic_features = active_prosodic_features
        self.n_prosodic = len(active_prosodic_features)

        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        self.tokenizer: (
            PreTrainedTokenizer | PreTrainedTokenizerFast
        ) = AutoTokenizer.from_pretrained(embedding_type)

        if self.tokenizer.cls_token_id is None:
            raise Exception("CLS token not found in tokenizer")
        self.CLS_token_id = self.tokenizer.cls_token_id

        if self.tokenizer.sep_token_id is None:
            raise Exception("SEP token not found in tokenizer")
        self.SEP_token_id = self.tokenizer.sep_token_id

        if self.tokenizer.unk_token_id is None:
            raise Exception("UNK token not found in tokenizer")
        self.UNK_token_id = self.tokenizer.unk_token_id

        if self.tokenizer.pad_token_id is None:
            raise Exception("PAD token not found in tokenizer")
        self.PAD_token_id = self.tokenizer.pad_token_id

        print(
            f"Special tokens: {self.CLS_token_id} (CLS), {self.SEP_token_id} (SEP), "
            f"{self.UNK_token_id} (UNK), {self.tokenizer.pad_token_id} (PAD)"
        )
        print(f"Active prosodic features: {active_prosodic_features or 'none'}")

        self._encode_conllu(sentences)

    def _encode_conllu(self, sentences: Iterable[sentenceJson_T]):
        self.sequences: List[SequenceTraining_T] = []
        valid_sentence_counter = 0
        for sentence_json in sentences:
            sequence = self._get_processed(sentence_json, valid_sentence_counter)
            if len(sequence.sequence_token_ids) > self.max_position_embeddings - 2:
                print("Discarding sentence", len(sequence.sequence_token_ids))
                continue
            self.sequences.append(sequence)
            valid_sentence_counter += 1

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx: int) -> SequenceTraining_T:
        return self.sequences[idx]

    T = TypeVar("T")

    def _pad_list(self, list_to_pad: List[T], padding_value: T, maxlen: int):
        if len(list_to_pad) > maxlen:
            raise Exception(
                f"Sequence length (={len(list_to_pad)}) exceeds maximum allowed "
                f"length ({maxlen})"
            )
        return list_to_pad + [padding_value] * (maxlen - len(list_to_pad))

    def _get_input(self, sequence: sentenceJson_T, idx: int) -> SequencePrediction_T:
        sequence_ids = [self.CLS_token_id]
        tok_starts_word = [False]
        idx_converter = [0]
        tokens_len = [1]

        for input_token in sequence["treeJson"]["nodesJson"].values():
            if not isinstance(input_token["ID"], str):
                continue
            form = input_token["FORM"]
            token_ids = self.tokenizer.encode(form, add_special_tokens=False)
            if len(token_ids) == 0:
                print(
                    f"WARNING: Input token {input_token['ID']} ('{form}') of sentence "
                    f"{sequence['metaJson']['sent_id']} is not present in the tokenizer"
                    " vocabulary; using UNK instead."
                )
                token_ids = [self.UNK_token_id]
            idx_converter.append(len(sequence_ids))
            tokens_len.append(len(token_ids))
            sequence_ids += token_ids
            tok_starts_word += [True] + [False] * (len(token_ids) - 1)

        sequence_ids = sequence_ids + [self.SEP_token_id]

        prosodic_features = _extract_prosodic_features(
            sequence, self.active_prosodic_features
        )

        return SequencePrediction_T(
            idx=idx,
            sentence_json=sequence,
            sequence_token_ids=sequence_ids,
            tok_starts_word=tok_starts_word,
            idx_converter=idx_converter,
            tokens_len=tokens_len,
            prosodic_features=prosodic_features,
        )

    def _get_output(
        self, sequence: sentenceJson_T, input: SequencePrediction_T
    ) -> SequenceTraining_T:
        uposs = [DUMMY_ID]
        xposs = [DUMMY_ID]
        heads = [DUMMY_ID]
        feats = [DUMMY_ID]
        lemma_scripts = [DUMMY_ID]
        deprels = [DUMMY_ID]
        skipped_tokens = 0

        for n_token, token in enumerate(sequence["treeJson"]["nodesJson"].values()):
            if not isinstance(token["ID"], str):
                skipped_tokens += 1
                continue

            token_len = input.tokens_len[n_token + 1 - skipped_tokens]
            token_padding = [DUMMY_ID] * (token_len - 1)

            upos = [
                self.annotation_schema.encode_upos(token["UPOS"], token["FORM"])
            ] + token_padding
            xpos = [
                self.annotation_schema.encode_xpos(token["XPOS"], token["FORM"])
            ] + token_padding
            feat = [
                self.annotation_schema.encode_feats(token["FEATS"], token["FORM"])
            ] + token_padding
            lemma_script = [
                self.annotation_schema.encode_lemma_script(
                    token["FORM"], token["LEMMA"]
                )
            ] + token_padding
            head = [sum(input.tokens_len[: token["HEAD"]])] + token_padding
            deprel = [
                self.annotation_schema.encode_deprel(token["DEPREL"], token["FORM"])
            ] + token_padding

            uposs += upos
            xposs += xpos
            heads += head
            deprels += deprel
            feats += feat
            lemma_scripts += lemma_script

        return SequenceTraining_T(
            pred_data=input,
            uposs=uposs,
            xposs=xposs,
            heads=heads,
            deprels=deprels,
            feats=feats,
            lemma_scripts=lemma_scripts,
        )

    def _get_processed(
        self, sentence_json: sentenceJson_T, idx: int
    ) -> SequenceTraining_T:
        pred_data = self._get_input(sentence_json, idx)
        return self._get_output(sentence_json, pred_data)

    def collate_predict(self, sentences: List[Sequence_T]) -> SequencePredictionBatch_T:
        max_sentence_length = max(
            [len(sentence.sequence_token_ids) for sentence in sentences]
        )
        # Prosodic features: pad to max number of words (idx_converter length - 1 for CLS)
        max_words = max(len(s.prosodic_features) for s in sentences) if self.n_prosodic else 0

        tok_starts_word_batch = tensor(
            [
                self._pad_list(sentence.tok_starts_word, False, max_sentence_length)
                for sentence in sentences
            ]
        )
        idx_converter_batch = tensor(
            [
                self._pad_list(sentence.idx_converter, DUMMY_ID, max_sentence_length)
                for sentence in sentences
            ]
        )
        idx_batch = tensor([sentence.idx for sentence in sentences])
        seq_ids_batch = tensor(
            [
                self._pad_list(
                    sentence.sequence_token_ids, self.CLS_token_id, max_sentence_length
                )
                for sentence in sentences
            ]
        )
        attn_masks = (seq_ids_batch != self.CLS_token_id).long()

        if self.n_prosodic > 0:
            padded_prosodic = [
                self._pad_list(
                    s.prosodic_features,
                    [PROSODIC_PAD] * self.n_prosodic,
                    max_words,
                )
                for s in sentences
            ]
            prosodic_tensor = torch.tensor(padded_prosodic, dtype=torch.float)
        else:
            prosodic_tensor = torch.zeros(len(sentences), 0, 0)

        return SequencePredictionBatch_T(
            idx=idx_batch,
            sequence_token_ids=seq_ids_batch,
            tok_starts_word=tok_starts_word_batch,
            attn_masks=attn_masks,
            idx_converter=idx_converter_batch,
            max_sentence_length=max_sentence_length,
            prosodic_features=prosodic_tensor,
        )

    def collate_train(
        self, sentences: List[SequenceTraining_T]
    ) -> SequenceTrainingBatch_T:
        batch_prediction_data = self.collate_predict(sentences)
        max_sentence_length = batch_prediction_data.max_sentence_length

        uposs_batch = tensor(
            [
                self._pad_list(sentence.uposs, DUMMY_ID, max_sentence_length)
                for sentence in sentences
            ]
        )
        xposs_batch = tensor(
            [
                self._pad_list(sentence.xposs, DUMMY_ID, max_sentence_length)
                for sentence in sentences
            ]
        )
        heads_batch = tensor(
            [
                self._pad_list(sentence.heads, DUMMY_ID, max_sentence_length)
                for sentence in sentences
            ]
        )
        deprels_batch = tensor(
            [
                self._pad_list(sentence.deprels, DUMMY_ID, max_sentence_length)
                for sentence in sentences
            ]
        )
        feats_batch = tensor(
            [
                self._pad_list(sentence.feats, DUMMY_ID, max_sentence_length)
                for sentence in sentences
            ]
        )
        lemma_scripts_batch = tensor(
            [
                self._pad_list(sentence.lemma_scripts, DUMMY_ID, max_sentence_length)
                for sentence in sentences
            ]
        )

        return SequenceTrainingBatch_T(
            batch_prediction_data,
            uposs=uposs_batch,
            xposs=xposs_batch,
            heads=heads_batch,
            deprels=deprels_batch,
            feats=feats_batch,
            lemma_scripts=lemma_scripts_batch,
        )

    def construct_sentence_prediction(
        self,
        idx,
        uposs_preds: List[int] = [],
        xposs_preds: List[int] = [],
        chuliu_heads: List[int] = [],
        deprels_pred_chulius: List[int] = [],
        feats_preds: List[int] = [],
        lemma_scripts_preds: List[int] = [],
        partial_pred_config=PartialPredictionConfig(),
    ) -> sentenceJson_T:
        predicted_sentence: sentenceJson_T = self.sequences[idx].sentence_json.copy()
        tokens = list(predicted_sentence["treeJson"]["nodesJson"].values())
        annotation_schema = self.annotation_schema

        for n_token, token in enumerate(tokens):
            if partial_pred_config.keep_upos == "NONE" or (
                partial_pred_config.keep_upos == "EXISTING"
                and token["UPOS"] == CONLLU_BLANK
            ):
                token["UPOS"] = annotation_schema.uposs[uposs_preds[n_token]]

            if partial_pred_config.keep_xpos == "NONE" or (
                partial_pred_config.keep_xpos == "EXISTING"
                and token["XPOS"] == CONLLU_BLANK
            ):
                token["XPOS"] = annotation_schema.xposs[xposs_preds[n_token]]

            if partial_pred_config.keep_heads == "NONE" or (
                partial_pred_config.keep_heads == "EXISTING"
                and token["HEAD"] == DUMMY_ID
            ):
                token["HEAD"] = chuliu_heads[n_token]

            if partial_pred_config.keep_deprels == "NONE" or (
                partial_pred_config.keep_deprels == "EXISTING"
                and token["DEPREL"] == CONLLU_BLANK
            ):
                token["DEPREL"] = annotation_schema.deprels[
                    deprels_pred_chulius[n_token]
                ]

            if partial_pred_config.keep_feats == "NONE" or (
                partial_pred_config.keep_feats == "EXISTING" and token["FEATS"] == {}
            ):
                token["FEATS"] = _featuresConllToJson(
                    annotation_schema.feats[feats_preds[n_token]]
                )

            if partial_pred_config.keep_lemmas == "NONE" or (
                partial_pred_config.keep_lemmas == "EXISTING"
                and token["LEMMA"] == CONLLU_BLANK
            ):
                lemma_script = annotation_schema.lemma_scripts[
                    lemma_scripts_preds[n_token]
                ]
                token["LEMMA"] = apply_lemma_rule(token["FORM"], lemma_script)
        return predicted_sentence

    def get_constrained_dependency_for_chuliu(self, idx: int) -> List[Tuple]:
        forced_relations: List[Tuple] = []
        sentence_json: sentenceJson_T = self.sequences[idx].sentence_json
        for token_json in sentence_json["treeJson"]["nodesJson"].values():
            if token_json["HEAD"] >= 0:
                forced_relations.append((int(token_json["ID"]), token_json["HEAD"]))
        return forced_relations
