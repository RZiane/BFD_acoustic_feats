from argparse import ArgumentParser, Namespace
from pathlib import Path
from timeit import default_timer as timer
from typing import Iterable, List, Tuple

import numpy as np
import torch
from conllup.conllup import sentenceJson_T, writeConlluFile
from torch import Tensor, nn
from torch.utils.data import DataLoader

from ..cmds.cmd import CMD, SubparsersType
from ..modules.BertForDepRel import BertForDeprel
from ..modules.BertForDepRelOutput import BertForDeprelBatchOutput
from ..utils.chuliu_edmonds_utils import chuliu_edmonds_one_root_with_constraints
from ..utils.load_data_utils import load_conllu_sentences, resolve_conllu_paths
from ..utils.scores_and_losses_utils import _deprel_pred_for_heads
from ..utils.types import CONFIG_FILE_NAME, MODEL_FILE_NAME, ModelParams_T, PredictionConfig
from ..utils.ud_dataset import (
    CopyOption,
    PartialPredictionConfig,
    SequencePredictionBatch_T,
    UDDataset,
)


class PredictCmd(CMD):
    def add_subparser(self, name: str, parser: SubparsersType) -> ArgumentParser:
        subparser = parser.add_parser(
            name, help="Use a trained model to make predictions."
        )
        subparser.add_argument("--model_path", "-f", type=Path)
        subparser.add_argument("--inpath", "-i", required=True, type=Path)
        subparser.add_argument("--outpath", "-o", type=Path)
        subparser.add_argument("--suffix", default="")
        subparser.add_argument("--overwrite", action="store_true")
        subparser.add_argument("--keep_heads", default="NONE")
        subparser.add_argument("--keep_deprels", default="NONE")
        subparser.add_argument("--keep_upos", default="NONE")
        subparser.add_argument("--keep_xpos", default="NONE")
        subparser.add_argument("--keep_feats", default="NONE")
        subparser.add_argument("--keep_lemmas", default="NONE")
        return subparser

    def run(self, args: Namespace):
        super().run(args)

        model_params = ModelParams_T.from_model_path(args.model_path)

        if args.batch_size:
            model_params.batch_size = args.batch_size
        if args.num_workers:
            model_params.num_workers = args.num_workers

        in_to_out_paths, partial_pred_config = self.__validate_args(args)

        model = BertForDeprel.load_single_pretrained_for_prediction(
            args.model_path, args.device_config.device
        )

        predictor = Predictor(
            model,
            PredictionConfig(
                batch_size=model_params.batch_size, num_workers=model_params.num_workers
            ),
            args.device_config.multi_gpu,
        )

        print("Starting Predictions ...")
        predicted_sentences_from_all_files: Iterable[sentenceJson_T] = []
        for in_path, out_path in in_to_out_paths.items():
            print(f"Loading dataset from {in_path}...")
            sentences = load_conllu_sentences(in_path)
            predicted_sentences, elapsed_seconds = predictor.predict(
                sentences, partial_pred_config
            )
            predicted_sentences_from_all_files += predicted_sentences
            writeConlluFile(out_path, predicted_sentences, overwrite=args.overwrite)
            print(
                f"Finished predicting `{out_path}, wrote {len(predicted_sentences)} "
                f"sents in {elapsed_seconds} secs`"
            )

        return predicted_sentences_from_all_files

    def __validate_args(self, args: Namespace):
        if not (args.model_path / CONFIG_FILE_NAME).is_file():
            raise Exception(f"no {CONFIG_FILE_NAME} found in {args.model_path}")
        if not (args.model_path / MODEL_FILE_NAME).is_file():
            raise Exception(f"no {MODEL_FILE_NAME} found in {args.model_path}")
        if args.num_workers < 0:
            raise Exception("num_workers must be >= 0")

        output_dir: Path = args.outpath
        if not output_dir.is_dir():
            output_dir.mkdir(parents=True)

        unvalidated_input_paths: List[Path] = []
        if args.inpath.is_dir():
            unvalidated_input_paths = resolve_conllu_paths(args.inpath)
        elif args.inpath.is_file():
            unvalidated_input_paths.append(args.inpath)
        else:
            raise BaseException(f"args.inpath must be a folder or a file; was {args.inpath}")

        in_to_out_paths = {}
        for input_path in unvalidated_input_paths:
            output_path = output_dir / input_path.name.replace(
                ".conllu", args.suffix + ".conllu"
            )
            if not args.overwrite and output_path.is_file():
                print(f"file '{output_path}' already exists, skipping ...")
                continue
            in_to_out_paths[input_path] = output_path

        partial_pred_config = PartialPredictionConfig(
            keep_upos=args.keep_upos,
            keep_xpos=args.keep_xpos,
            keep_feats=args.keep_feats,
            keep_deprels=args.keep_deprels,
            keep_heads=args.keep_heads,
            keep_lemmas=args.keep_lemmas,
        )
        return in_to_out_paths, partial_pred_config


class Predictor:
    def __init__(self, model: BertForDeprel, config: PredictionConfig, multi_gpu: bool):
        self.bert_for_deprel_model = model
        self.model = model
        self.config = config
        self.multi_gpu = multi_gpu
        self.device = model.device

        if self.multi_gpu:
            print("MODEL TO MULTI GPU")
            self.model = nn.DataParallel(self.model)

        self.data_loader_params = {
            "batch_size": config.batch_size,
            "num_workers": config.num_workers,
        }

    def activate(self, model_name: str):
        self.bert_for_deprel_model.activate(model_name)

    def predict(
        self,
        input_sents: Iterable[sentenceJson_T],
        partial_pred_config=PartialPredictionConfig(),
    ) -> Tuple[List[sentenceJson_T], float]:
        pred_dataset = self.bert_for_deprel_model.encode_dataset(input_sents)
        pred_loader = DataLoader(
            pred_dataset,
            collate_fn=pred_dataset.collate_predict,
            shuffle=False,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            pin_memory=True,
        )
        print(
            f"Loaded {len(pred_dataset):5} sentences, ({len(pred_loader):3} batches)"
        )
        start = timer()
        predicted_sentences: List[sentenceJson_T] = []
        parsed_sentence_counter = 0
        batch: SequencePredictionBatch_T
        self.model.eval()
        with torch.no_grad():
            for batch in pred_loader:
                preds = self.model.forward(batch).detach()

                time_from_start = 0
                parsing_speed = 0
                for predicted_sentence in self.__prediction_iterator(
                    batch, preds, pred_dataset, partial_pred_config
                ):
                    predicted_sentences.append(predicted_sentence)
                    parsed_sentence_counter += 1
                    time_from_start = timer() - start
                    parsing_speed = int(
                        round(((parsed_sentence_counter + 1) / time_from_start) / 100, 2) * 100
                    )

                print(
                    "Predicting: "
                    f"{100 * (parsed_sentence_counter + 1)/len(pred_dataset):.2f}%"
                    f" complete. {time_from_start:.2f} seconds in file "
                    f"({parsing_speed} sents/sec)."
                )
        end = timer()
        return predicted_sentences, round(end - start, 2)

    def __get_constrained_dependencies(
        self,
        heads_pred_sentence,
        deprels_pred,
        tok_starts_word,
        keep_heads: CopyOption,
        pred_dataset: UDDataset,
        n_sentence: int,
        idx_converter_sentence: Tensor,
    ):
        head_true_like = heads_pred_sentence.max(dim=0).indices
        chuliu_heads_pred = head_true_like.clone().cpu().numpy()
        chuliu_heads_list: List[int] = []

        tok_starts_word_or_is_root = tok_starts_word.clone()
        tok_starts_word_or_is_root[0] = True
        heads_pred_np = heads_pred_sentence[:, tok_starts_word_or_is_root][
            tok_starts_word_or_is_root
        ]
        heads_pred_np = heads_pred_np.cpu().numpy()

        forced_relations: List[Tuple] = []
        if keep_heads == "EXISTING":
            forced_relations = pred_dataset.get_constrained_dependency_for_chuliu(n_sentence)

        chuliu_heads_vector = chuliu_edmonds_one_root_with_constraints(
            np.transpose(heads_pred_np, (1, 0)), forced_relations
        )
        chuliu_heads_vector = chuliu_heads_vector[1:]
        for i_dependent_word, chuliu_head_pred in enumerate(chuliu_heads_vector):
            chuliu_heads_pred[
                idx_converter_sentence[i_dependent_word + 1]
            ] = idx_converter_sentence[chuliu_head_pred]
            chuliu_heads_list.append(int(chuliu_head_pred))

        chuliu_heads_pred = torch.tensor(chuliu_heads_pred).to(deprels_pred.device)
        deprels_pred_chuliu = _deprel_pred_for_heads(
            deprels_pred.unsqueeze(0), chuliu_heads_pred.unsqueeze(0)
        ).squeeze(0)

        return chuliu_heads_list, deprels_pred_chuliu

    def __prediction_iterator(
        self,
        batch: SequencePredictionBatch_T,
        preds: BertForDeprelBatchOutput,
        pred_dataset: UDDataset,
        partial_pred_config: PartialPredictionConfig,
    ):
        idx_batch = batch.idx
        for i_sentence in range(batch.sequence_token_ids.size()[0]):
            raw_sentence_preds = preds.distributions_for_sentence(i_sentence)
            sentence_idx = idx_batch[i_sentence]
            n_sentence = int(sentence_idx)

            chuliu_heads_list, deprels_pred_chuliu = self.__get_constrained_dependencies(
                heads_pred_sentence=raw_sentence_preds.heads,
                deprels_pred=raw_sentence_preds.deprels,
                tok_starts_word=raw_sentence_preds.tok_starts_word,
                pred_dataset=pred_dataset,
                keep_heads=partial_pred_config.keep_heads,
                n_sentence=n_sentence,
                idx_converter_sentence=raw_sentence_preds.idx_converter,
            )

            mask = raw_sentence_preds.tok_starts_word
            deprels_pred_chuliu_list = (
                deprels_pred_chuliu.max(dim=0).indices[mask].tolist()
            )
            uposs_pred_list = raw_sentence_preds.uposs.max(dim=1).indices[mask].tolist()
            xposs_pred_list = raw_sentence_preds.xposs.max(dim=1).indices[mask].tolist()
            feats_pred_list = raw_sentence_preds.feats.max(dim=1).indices[mask].tolist()
            lemma_scripts_pred_list = (
                raw_sentence_preds.lemma_scripts.max(dim=1).indices[mask].tolist()
            )

            yield pred_dataset.construct_sentence_prediction(
                n_sentence,
                uposs_pred_list,
                xposs_pred_list,
                chuliu_heads_list,
                deprels_pred_chuliu_list,
                feats_pred_list,
                lemma_scripts_pred_list,
                partial_pred_config=partial_pred_config,
            )
