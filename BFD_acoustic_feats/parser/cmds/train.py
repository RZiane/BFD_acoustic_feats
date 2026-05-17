import json
import sys
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, TypeVar

from conllup.conllup import sentenceJson_T
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

from ..cmds.cmd import CMD, SubparsersType
from ..modules.BertForDepRel import (
    BertForDeprel,
    DataDescription,
    EvalResult,
    TrainingDiagnostics,
)
from ..utils.annotation_schema import compute_annotation_schema
from ..utils.load_data_utils import load_conllu_sentences_mapping
from ..utils.types import (
    ALL_PROSODIC_FEATURES,
    DataclassJSONEncoder,
    ModelParams_T,
    TrainingConfig,
)

T = TypeVar("T")


class ListDataset(Dataset[T]):
    def __init__(self, sentences: List[T]):
        self.sentences = sentences

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx) -> T:
        return self.sentences[idx]


class TrainCmd(CMD):
    def add_subparser(self, name: str, parser: SubparsersType) -> ArgumentParser:
        subparser = parser.add_parser(name, help="Train a model.")
        subparser.add_argument(
            "--new_model_path", "-f", type=Path, help="Path to write new model to"
        )
        subparser.add_argument(
            "--embedding_type",
            "-e",
            help="bert type to use (see huggingface models list)",
        )
        subparser.add_argument("--max_epoch", type=int)
        subparser.add_argument("--patience", type=int)
        subparser.add_argument(
            "--ftrain",
            required=True,
            type=Path,
            help="path to train file or folder (.conllu)",
        )
        subparser.add_argument(
            "--ftest",
            type=Path,
            help="path to test file or folder (.conllu)",
        )
        subparser.add_argument(
            "--split_ratio",
            default=0.8,
            type=float,
            help="train/test split ratio when --ftest is not provided",
        )
        subparser.add_argument(
            "--pretrained_path",
            type=Path,
            help="Path of pretrained model to fine-tune from",
        )
        subparser.add_argument(
            "--overwrite_pretrain_classifiers",
            action="store_true",
            help="erase pretrained classifier heads and recompute annotation schema",
        )
        subparser.add_argument(
            "--prosodic_features",
            nargs="*",
            default=[],
            choices=ALL_PROSODIC_FEATURES,
            metavar="FEAT",
            help=(
                f"Prosodic features to use. Choices: {ALL_PROSODIC_FEATURES}. "
                "Leave empty for baseline (condition A). "
                "Example: --prosodic_features dur_norm pause_before pause_after"
            ),
        )
        return subparser

    def run(self, args):
        super().run(args)

        try:
            model_params = ModelParams_T.from_model_path(args.new_model_path)
        except FileNotFoundError:
            model_params = ModelParams_T()

        if not args.new_model_path.is_dir():
            args.new_model_path.mkdir(parents=True)

        if args.embedding_type:
            model_params.embedding_type = args.embedding_type
        if args.max_epoch:
            model_params.max_epoch = args.max_epoch
        if args.patience:
            model_params.patience = args.patience
        if args.batch_size:
            model_params.batch_size = args.batch_size
        if args.num_workers:
            model_params.num_workers = args.num_workers

        prosodic_features: List[str] = args.prosodic_features or []
        print(f"Prosodic features: {prosodic_features or 'none (baseline)'}")

        diagnostics: Dict[str, Any] = {}

        train_path_to_sentences = load_conllu_sentences_mapping(args.ftrain)
        train_sentences = [
            sentence
            for sentence_list in train_path_to_sentences.values()
            for sentence in sentence_list
        ]
        diagnostics["train_paths"] = list(train_path_to_sentences.keys())
        diagnostics["prosodic_features"] = prosodic_features

        if args.ftest:
            print(f"Using {args.ftrain} for training and {args.ftest} for testing")
            test_path_to_sentences = load_conllu_sentences_mapping(args.ftest)
            test_sentences = [
                sentence
                for sentence_list in test_path_to_sentences.values()
                for sentence in sentence_list
            ]
            diagnostics["test_sources"] = list(test_path_to_sentences.keys())
        else:
            print(
                f"Splitting {args.ftrain} into train/test with ratio {args.split_ratio}"
            )
            train_size = int(len(train_sentences) * args.split_ratio)
            test_size = len(train_sentences) - train_size
            train_sentences, test_sentences = random_split(
                dataset=ListDataset(train_sentences), lengths=[train_size, test_size]
            )  # type: ignore
            diagnostics["test_sources"] = [
                f"split with train/test ratio {args.split_ratio}"
            ]

        train_data_annotation_schema = compute_annotation_schema(iter(train_sentences))

        if args.pretrained_path:
            diagnostics["pretrained_path"] = args.pretrained_path
            print("Loading pretrained model...")
            if args.pretrained_path.resolve() == args.new_model_path.resolve():
                raise ValueError(
                    "The pretrained model and the new model have the same path."
                )
            if args.overwrite_pretrain_classifiers:
                model = BertForDeprel.load_pretrained_for_retraining(
                    args.pretrained_path,
                    train_data_annotation_schema,
                    args.device_config.device,
                    prosodic_features=prosodic_features,
                )
            else:
                model = BertForDeprel.load_pretrained_for_finetuning(
                    args.pretrained_path,
                    train_data_annotation_schema,
                    args.device_config.device,
                    prosodic_features=prosodic_features,
                )
        else:
            print("Creating model for training...")
            model = BertForDeprel.new_model(
                model_params.embedding_type,
                train_data_annotation_schema,
                args.device_config.device,
                prosodic_features=prosodic_features,
            )

        model.add_diagnostic("training_command", sys.argv)
        for k, v in diagnostics.items():
            model.add_diagnostic(k, v)

        training_config = TrainingConfig(
            max_epochs=model_params.max_epoch,
            patience=model_params.patience,
            batch_size=model_params.batch_size,
            num_workers=model_params.num_workers,
            metadata=diagnostics,
        )
        trainer = Trainer(training_config, args.device_config.multi_gpu)
        trainer.train_until_quiescence(
            model, iter(train_sentences), iter(test_sentences), args.new_model_path
        )


class Trainer:
    def __init__(self, config: TrainingConfig, multi_gpu: bool = False):
        self.multi_gpu = multi_gpu
        if self.multi_gpu:
            print("MODEL TO MULTI GPU")
            self.model = nn.DataParallel(self.model)
        self.config = config

    def train_until_quiescence(
        self,
        model: BertForDeprel,
        train_sentences: Iterable[sentenceJson_T],
        test_sentences: Iterable[sentenceJson_T],
        output_dir: Path,
    ) -> EvalResult:
        path_scores_history = output_dir / "scores.history.json"
        path_scores_best = output_dir / "scores.best.json"

        best_loss = float("inf")
        best_LAS = float("-inf")
        best_epoch_results = None
        epochs_without_improvement = 0

        history = []
        total_timer_start = datetime.now()
        for epoch, epoch_results in enumerate(
            self.train(model, train_sentences, test_sentences)
        ):
            print(epoch_results)
            loss_epoch = epoch_results.loss_epoch
            LAS_epoch = epoch_results.LAS_epoch

            is_best_loss = loss_epoch < best_loss
            is_best_LAS = LAS_epoch > best_LAS
            saved = False
            stopping_early = False

            if is_best_loss or is_best_LAS:
                epochs_without_improvement = 0
                if is_best_loss:
                    best_loss = loss_epoch
                    print("best epoch loss so far")
                if is_best_LAS:
                    best_LAS = LAS_epoch
                    print("best epoch LAS so far")
                print("Saving model")
                model.save(output_dir, self.config)  # type: ignore
                saved = True
                best_epoch_results = epoch_results
            else:
                epochs_without_improvement += 1
                print(f"no improvement since {epochs_without_improvement} epoch")
                if epochs_without_improvement >= self.config.patience:
                    print(
                        f"Stopping early ({self.config.patience} epochs without improvement)"
                    )
                    print("\nbest result : ", best_epoch_results)
                    stopping_early = True

            assert epoch_results.data_description is not None
            diagnostics = TrainingDiagnostics(
                data_description=epoch_results.data_description,
                epoch=epoch,
                saved=saved,
                is_best_loss=is_best_loss,
                is_best_LAS=is_best_LAS,
                epochs_without_improvement=epochs_without_improvement,
                stopping_early=stopping_early,
            )
            epoch_results._set_diagnostic_info(diagnostics)
            del epoch_results.data_description
            history.append(epoch_results.rounded(3))
            with open(path_scores_history, "w") as outfile:
                outfile.write(json.dumps(history, indent=4, cls=DataclassJSONEncoder))

            if saved:
                with open(path_scores_best, "w") as outfile:
                    outfile.write(
                        json.dumps(epoch_results, indent=4, cls=DataclassJSONEncoder)
                    )

            if stopping_early or epoch >= self.config.max_epochs:
                break

        total_time_elapsed = datetime.now() - total_timer_start
        print(f"Training finished. Total time elapsed = {total_time_elapsed}")
        with (output_dir / ".finished").open("w") as outfile:
            outfile.write("")

        assert best_epoch_results is not None
        return best_epoch_results

    def train(
        self,
        model: BertForDeprel,
        train_sentences: Iterable[sentenceJson_T],
        test_sentences: Iterable[sentenceJson_T],
    ) -> Generator[EvalResult, None, None]:
        train_dataset = model.encode_dataset(train_sentences)
        test_dataset = model.encode_dataset(test_sentences)

        train_loader = DataLoader(
            train_dataset,
            collate_fn=train_dataset.collate_train,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            shuffle=True,
            pin_memory=True,
        )
        test_loader = DataLoader(
            test_dataset,
            collate_fn=train_dataset.collate_train,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            shuffle=True,
            pin_memory=True,
        )

        print(
            f"{'train:':6} {len(train_dataset):5} sentences, {len(train_loader):3} batches"
        )
        print(
            f"{'test:':6} {len(test_dataset):5} sentences, {len(test_loader):3} batches"
        )
        data_description = DataDescription(
            n_train_sents=len(train_dataset),
            n_test_sents=len(test_dataset),
            n_train_batches=len(train_loader),
            n_test_batches=len(test_loader),
        )

        epoch = 0
        print(f"-----   Epoch {epoch}   -----")
        no_train_results: EvalResult = model.eval_on_dataset(test_loader)  # type: ignore
        no_train_results.data_description = DataDescription(0, 0, 0, 0)
        yield no_train_results

        while True:
            epoch += 1
            print(f"-----   Epoch {epoch}   -----")
            model.train_epoch(train_loader)  # type: ignore
            results = model.eval_on_dataset(test_loader)  # type: ignore
            results.data_description = data_description
            yield results
