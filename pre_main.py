import os
import time

from Pre_Train import Tran
from rl_experiment import SHARED_VERSIONS, experiment_args

import random
import numpy as np

import torch

# 固定随机种子工具函数
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def record_time(start_time, eventlog, seed, version):
    total_training_time_seconds = time.perf_counter() - start_time

    total_training_time_hours = total_training_time_seconds / 3600

    folder = f'train_time/{version}' if version in SHARED_VERSIONS else 'train_time'
    time_file_path = f'{folder}/{eventlog}/first_training_time_{seed}.txt'
    os.makedirs(f'{folder}/{eventlog}', exist_ok=True)

    with open(time_file_path, 'w') as time_file:
        time_file.write(f"training time: {total_training_time_hours:.3f} hours\n")

    print("-" * 90)
    print("\n")

    print(f"seed {seed} ---Total training time: {total_training_time_hours:.3f} hours")


if __name__ == '__main__':
    seed_list = [133, 188, 456, 789, 1666]
    # seed_list = [789, 1666]

    list_eventlog = [
        'bpi13_closed_problems',
        'bpi13_problems',
        'OTC',
        'bpi13_incidents',
        'bpi12w_complete',
        'p2p',
        'bpi12_all_complete',
        'BPI2020_Prepaid',
        # 'Sepsis_Cases',
        # 'BPI2020_International_Declarations',
    ]
    version = 'v12'

    args, options = experiment_args(
        datasets=list_eventlog, seeds=seed_list, version=version, allow_training_options=True
    )
    for eventlog in args.datasets:
        for seed in args.seeds:
            start_total = time.perf_counter()
            choices = ["shared"] if args.version in SHARED_VERSIONS else range(4)
            for choice in choices:
                set_seed(seed)
                Tran(eventlog, choice=choice, seed=seed, version=args.version).tran_main(options)
            record_time(start_total, eventlog, seed, args.version)
