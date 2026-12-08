"""Structured-pruning entry point."""

import argparse
import json

from engine.core import YAMLConfig, yaml_utils
from engine.extre_module.torch_utils import check_cuda
from engine.logger_module import get_logger
from engine.misc import dist_utils
from engine.solver import TASKS

logger = get_logger(__name__)


def main(args):
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)
    check_cuda()
    updates = yaml_utils.parse_cli(args.update)
    updates.update({key: value for key, value in vars(args).items() if key not in {'update'} and value is not None})
    cfg = YAMLConfig(args.config, **updates)
    logger.info(json.dumps(cfg.__dict__, indent=4, ensure_ascii=False, default=str))
    TASKS[cfg.yaml_cfg['task']](cfg).compress()
    dist_utils.cleanup()


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('-w', '--weights', help='trusted local base checkpoint')
    parser.add_argument('-d', '--device')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output-dir')
    parser.add_argument('--summary-dir')
    parser.add_argument('-u', '--update', nargs='+', help='override config, e.g. speed_up=1.01')
    parser.add_argument('--print-method', default='builtin')
    parser.add_argument('--print-rank', type=int, default=0)
    parser.add_argument('--local-rank', type=int)
    return parser


if __name__ == '__main__':
    main(build_arg_parser().parse_args())
