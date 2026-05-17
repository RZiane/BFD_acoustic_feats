import argparse
from typing import Dict

import torch

from parser.cmds import PredictCmd, TrainCmd
from parser.cmds.cmd import CMD
from parser.utils.gpu_utils import get_devices_configuration
from parser.utils.types import ModelParams_T

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="BertForDeprel with prosodic features for oral Haitian Creole"
    )
    subparsers = parser.add_subparsers(title="Commands", dest="mode")
    subcommands: Dict[str, CMD] = {"predict": PredictCmd(), "train": TrainCmd()}
    for name, subcommand in subcommands.items():
        subparser = subcommand.add_subparser(name, subparsers)
        subparser.add_argument(
            "--gpu_ids",
            default="-2",
            help="ID of GPU to use (-1 for cpu, -2 for all gpus, 0 for gpu 0)",
        )
        subparser.add_argument("--batch_size", type=int)
        subparser.add_argument(
            "--num_workers",
            default=8,
            type=int,
        )
        subparser.add_argument(
            "--seed",
            "-s",
            default=42,
            type=int,
        )

    args = parser.parse_args()

    print(f"Set the seed for generating random numbers to {args.seed}")
    torch.manual_seed(args.seed)

    args.device_config = get_devices_configuration(args.gpu_ids)

    print(f"Running subcommand '{args.mode}'")
    cmd = subcommands[args.mode]
    cmd.run(args)
