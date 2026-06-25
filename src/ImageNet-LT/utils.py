# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import argparse
from logging import getLogger
import pickle
import os

import numpy as np
import torch

from logger import create_logger, PD_Stats

import torch.distributed as dist

FALSY_STRINGS = {"off", "false", "0"}
TRUTHY_STRINGS = {"on", "true", "1"}


logger = getLogger()


def bool_flag(s):
    """
    Parse boolean arguments from the command line.
    """
    if s.lower() in FALSY_STRINGS:
        return False
    elif s.lower() in TRUTHY_STRINGS:
        return True
    else:
        raise argparse.ArgumentTypeError("invalid value for a boolean flag")


def init_distributed_mode(args):
    """
    Initialize the following variables:
        - world_size
        - rank
    """

    args.is_slurm_job = "SLURM_JOB_ID" in os.environ

    if args.is_slurm_job:
        args.rank = int(os.environ["SLURM_PROCID"])
        args.world_size = int(os.environ["SLURM_NNODES"]) * int(
            os.environ["SLURM_TASKS_PER_NODE"][0]
        )
    else:
        # multi-GPU job (local or multi-node) - jobs started with torch.distributed.launch
        # read environment variables
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])

    # prepare distributed
    dist.init_process_group(
        backend="nccl",
        init_method=args.dist_url,
        world_size=args.world_size,
        rank=args.rank,
    )

    # set cuda device
    args.gpu_to_work_on = args.rank % torch.cuda.device_count()
    torch.cuda.set_device(args.gpu_to_work_on)
    return


def initialize_exp(params, *args, dump_params=True):
    """
    Initialize the experience:
    - dump parameters
    - create checkpoint repo
    - create a logger
    - create a panda object to keep track of the training statistics
    """

    # dump parameters
    if dump_params:
        pickle.dump(params, open(os.path.join(params.dump_path, "params.pkl"), "wb"))

    # create repo to store checkpoints
    params.dump_checkpoints = os.path.join(params.dump_path, "checkpoints")
    if not params.rank and not os.path.isdir(params.dump_checkpoints):
        os.mkdir(params.dump_checkpoints)

    # create a panda object to log loss and acc
    training_stats = PD_Stats(
        os.path.join(params.dump_path, "stats" + str(params.rank) + ".pkl"), args
    )

    # create a logger
    logger = create_logger(
        os.path.join(params.dump_path, "train.log"), rank=params.rank
    )
    logger.info("============ Initialized logger ============")
    logger.info(
        "\n".join("%s: %s" % (k, str(v)) for k, v in sorted(dict(vars(params)).items()))
    )
    logger.info("The experiment will be stored in %s\n" % params.dump_path)
    logger.info("")
    return logger, training_stats


def restart_from_checkpoint(ckp_paths, run_variables=None, **kwargs):
    """
    Re-start from checkpoint
    """
    # look for a checkpoint in exp repository
    if isinstance(ckp_paths, list):
        for ckp_path in ckp_paths:
            if os.path.isfile(ckp_path):
                break
    else:
        ckp_path = ckp_paths

    if not os.path.isfile(ckp_path):
        return

    logger.info("Found checkpoint at {}".format(ckp_path))

    # open checkpoint file
    checkpoint = torch.load(
        ckp_path, map_location="cuda:" + str(torch.distributed.get_rank() % torch.cuda.device_count())
    )

    # key is what to look for in the checkpoint file
    # value is the object to load
    # example: {'state_dict': model}
    for key, value in kwargs.items():
        if key in checkpoint and value is not None:
            try:
                msg = value.load_state_dict(checkpoint[key], strict=False)
                print(msg)
            except TypeError:
                msg = value.load_state_dict(checkpoint[key])
            logger.info("=> loaded {} from checkpoint '{}'".format(key, ckp_path))
        else:
            logger.warning(
                "=> failed to load {} from checkpoint '{}'".format(key, ckp_path)
            )

    # re load variable important for the run
    if run_variables is not None:
        for var_name in run_variables:
            if var_name in checkpoint:
                run_variables[var_name] = checkpoint[var_name]


def fix_random_seeds(seed=31):
    """
    Fix random seeds.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


class AverageMeter(object):
    """computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

class ShotMeter(object):
    def __init__(self, train_targets):
        """
        根据训练集 targets 自动划分 Many/Medium/Few
        """
        # 1. 统计训练集每个类的样本数
        self.num_classes = 1000
        train_targets = np.array(train_targets)
        class_counts = np.bincount(train_targets, minlength=self.num_classes)
        
        # 2. 定义分组掩码 (Boolean Masks)
        self.many_mask = torch.tensor(class_counts > 100).cuda()
        self.med_mask = torch.tensor((class_counts >= 20) & (class_counts <= 100)).cuda()
        self.few_mask = torch.tensor(class_counts < 20).cuda()
        
        # 3. 初始化验证集统计容器
        self.reset()

    def reset(self):
        # 记录每个类预测正确的次数
        self.correct_per_class = torch.zeros(self.num_classes).cuda()
        # 记录每个类在验证集中出现的总次数
        self.total_per_class = torch.zeros(self.num_classes).cuda()

    def update(self, logits, targets):
        """
        在验证循环中调用
        """
        preds = logits.argmax(dim=1)
        
        # 统计每个样本
        # 使用 scatter_add_ 进行向量化统计，比 for 循环快
        ones = torch.ones_like(targets).float()
        self.total_per_class.scatter_add_(0, targets, ones)
        
        is_correct = (preds == targets).float()
        self.correct_per_class.scatter_add_(0, targets, is_correct)

    def get_shot_stats(self):
        """
        DDP 同步并计算结果
        """
        # 1. DDP 同步: 把所有显卡的统计结果加起来
        import torch.distributed as dist
        if dist.is_initialized():
            dist.all_reduce(self.correct_per_class, op=dist.ReduceOp.SUM)
            dist.all_reduce(self.total_per_class, op=dist.ReduceOp.SUM)
            
        # 2. 计算准确率
        # Many
        many_correct = self.correct_per_class[self.many_mask].sum().item()
        many_total = self.total_per_class[self.many_mask].sum().item()
        many_acc = (many_correct / many_total * 100) if many_total > 0 else 0.0
        
        # Medium
        med_correct = self.correct_per_class[self.med_mask].sum().item()
        med_total = self.total_per_class[self.med_mask].sum().item()
        med_acc = (med_correct / med_total * 100) if med_total > 0 else 0.0
        
        # Few
        few_correct = self.correct_per_class[self.few_mask].sum().item()
        few_total = self.total_per_class[self.few_mask].sum().item()
        few_acc = (few_correct / few_total * 100) if few_total > 0 else 0.0
        
        # Overall (用于核对)
        overall_acc = self.correct_per_class.sum().item() / self.total_per_class.sum().item() * 100
        
        return many_acc, med_acc, few_acc, overall_acc