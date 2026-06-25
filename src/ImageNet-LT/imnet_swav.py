import argparse
import math
import os
import shutil
import time
from logging import getLogger
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast 
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from timm.utils import ModelEmaV2
from distributed_sampler import DistributedWeightedSampler
from utils import (
    bool_flag, initialize_exp, restart_from_checkpoint, fix_random_seeds, 
    AverageMeter, init_distributed_mode, accuracy,ShotMeter
)
from multicropdataset import MultiCropDataset
import resnet50 as resnet_models 

logger = getLogger()

parser = argparse.ArgumentParser(description="ImageNet-LT")

# ========================= Data Params =========================
parser.add_argument("--data_path", type=str, required=True, help="path to dataset")
parser.add_argument("--nmb_crops", type=int, default=[2, 6], nargs="+")
parser.add_argument("--size_crops", type=int, default=[224, 96], nargs="+")
parser.add_argument("--min_scale_crops", type=float, default=[0.14, 0.05], nargs="+")
parser.add_argument("--max_scale_crops", type=float, default=[1.0, 0.14], nargs="+")

# ========================= SwAV Params =========================
parser.add_argument("--crops_for_assign", type=int, nargs="+", default=[0, 1])
parser.add_argument("--temperature", default=0.1, type=float)
parser.add_argument("--epsilon", default=0.05, type=float)
parser.add_argument("--sinkhorn_iterations", default=3, type=int)
parser.add_argument("--feat_dim", default=256, type=int)
parser.add_argument("--nmb_prototypes", default=4000, type=int)
parser.add_argument("--queue_length", type=int, default=8192) 
parser.add_argument("--epoch_queue_starts", type=int, default=20)
parser.add_argument("--freeze_prototypes_niters", default=313, type=int)

# ========================= Training Params =========================
parser.add_argument("--epochs", default=100, type=int)
parser.add_argument("--batch_size", default=128, type=int, help="batch size per gpu")
parser.add_argument("--base_lr", default=0.4, type=float, help="base learning rate")
parser.add_argument("--final_lr", type=float, default=0.0015, help="final learning rate")
parser.add_argument("--wd", default=1e-4, type=float, help="weight decay")
parser.add_argument("--warmup_epochs", default=5, type=int)
parser.add_argument("--start_warmup", default=0, type=float)
parser.add_argument("--dist_url", default="env://", type=str)
parser.add_argument("--world_size", default=-1, type=int)
parser.add_argument("--rank", default=0, type=int)
parser.add_argument("--arch", default="resnet50", type=str)
parser.add_argument("--hidden_mlp", default=2048, type=int)
parser.add_argument("--workers", default=10, type=int)
parser.add_argument("--checkpoint_freq", type=int, default=50)
parser.add_argument("--use_fp16", type=bool_flag, default=True)
parser.add_argument("--dump_path", type=str, default="./experiments/imnet")
parser.add_argument("--seed", type=int, default=31)

# ========================= SOTA Strategies =========================
parser.add_argument("--swav_weight", default=1.0, type=float)
parser.add_argument("--sup_weight", default=1.0, type=float)
parser.add_argument("--sampler_q", default=0.5, type=float, help="0.5 for Sqrt Sampling")
parser.add_argument("--cmo_alpha", default=1.0, type=float, help="Mixup alpha for CMO")
parser.add_argument("--lade_tau", default=1.0, type=float, help="Logit Adjustment Tau")
parser.add_argument("--ema_decay", default=0.999, type=float, help="EMA decay rate")
 
# =============================================================
# Helper: CMO Mixup (CutMix style)
# =============================================================
def cmo_mixup(inputs, targets, alpha=1.0):
    """
    Apply CutMix to the batch.
    Since we use Sqrt Sampler, the batch inherently contains more tail samples than random sampling.
    Mixing within the batch serves as a proxy for CMO.
    """
    lam = np.random.beta(alpha, alpha)
    batch_size = inputs.size(0)
    index = torch.randperm(batch_size).to(inputs.device)

    target_a = targets
    target_b = targets[index]

    # Generate CutMix Mask
    W, H = inputs.size(2), inputs.size(3)
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    # Paste
    # inputs[:, :, bbx1:bbx2, bby1:bby2] = inputs[index, :, bbx1:bbx2, bby1:bby2]
    
    # Adjust lambda to exact pixel ratio
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    return inputs, targets, targets, 1.0


def main():
    global args
    args = parser.parse_args()
    init_distributed_mode(args)
    fix_random_seeds(args.seed)
    logger, training_stats = initialize_exp(args, "epoch", "loss")

    #1. Dataset & Sqrt Sampler 
    train_dataset = MultiCropDataset(
        os.path.join(args.data_path, 'train'),
        args.size_crops, args.nmb_crops, args.min_scale_crops, args.max_scale_crops,
    )
    
    # Sqrt Sampling
    sampler = DistributedWeightedSampler(train_dataset, args.world_size, args.rank, q=args.sampler_q)
    
    train_loader = DataLoader(
        train_dataset,
        sampler=sampler,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True
    )
    train_targets_list = train_dataset.targets
    shot_meter = ShotMeter(train_targets_list)
    if args.rank == 0:
        logger.info(f"Many classes: {shot_meter.many_mask.sum().item()}")
        logger.info(f"Medium classes: {shot_meter.med_mask.sum().item()}")
        logger.info(f"Few classes: {shot_meter.few_mask.sum().item()}")

    if args.rank == 0:
        logger.info("Calculating class priors for LADE...")

    all_targets = np.array(train_dataset.targets)
    cls_counts = np.bincount(all_targets)
    cls_priors = cls_counts / np.sum(cls_counts)
    log_priors = torch.tensor(np.log(cls_priors + 1e-9)).float().cuda()
    
    # Validation Data
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_dataset = datasets.ImageFolder(os.path.join(args.data_path, 'val'), transform=val_transform)
    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False)
    val_loader = DataLoader(
        val_dataset, sampler=val_sampler, batch_size=args.batch_size, 
        num_workers=args.workers, pin_memory=True
    )

    # ============ 2. Model ============
    model = resnet_models.__dict__[args.arch](
        normalize=True,
        hidden_mlp=args.hidden_mlp,
        output_dim=args.feat_dim,
        nmb_prototypes=args.nmb_prototypes,
        num_classes=1000 
    )
    
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.cuda()
    model_ema = ModelEmaV2(model,decay=args.ema_decay)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu_to_work_on])

    # ============ 3. Optimizer & Scheduler ============
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.base_lr,
        momentum=0.9,
        weight_decay=args.wd,
    )
    
    warmup_lr_schedule = np.linspace(0, args.base_lr, len(train_loader) * 5)
    iters = np.arange(len(train_loader) * (args.epochs - 5))
    cosine_lr_schedule = np.array([0.001 + 0.5 * (args.base_lr - 0.001) * (1 + \
                         math.cos(math.pi * t / len(iters))) for t in iters])
    lr_schedule = np.concatenate((warmup_lr_schedule, cosine_lr_schedule))

    scaler = GradScaler()
    best_acc = 0.0
    best_acc_ema = 0.0
    # ============ 4. Loop ============
    for epoch in range(args.epochs):
        train_loader.sampler.set_epoch(epoch)
        
        train_one_epoch(train_loader, model, model_ema, optimizer, epoch, lr_schedule, scaler, log_priors)
        val_acc = validate(val_loader, model, args,shot_meter, use_tta=True)
        val_acc_ema = validate(val_loader, model_ema.module, args,shot_meter, use_tta=True)
        # Save
        if args.rank == 0:
            save_dict = {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_acc": best_acc,
            }
            torch.save(save_dict, os.path.join(args.dump_path, "checkpoint.pth.tar"))
            
            if epoch % args.checkpoint_freq == 0 or epoch == args.epochs - 1:
                shutil.copyfile(
                    os.path.join(args.dump_path, "checkpoint.pth.tar"),
                    os.path.join(args.dump_path, "ckp-" + str(epoch) + ".pth"),
                )
            
            if val_acc > best_acc:
                best_acc = val_acc
                logger.info(f"🐱New Best Accuracy: {best_acc:.2f}% at epoch {epoch}")
                shutil.copyfile(
                    os.path.join(args.dump_path, "checkpoint.pth.tar"),
                    os.path.join(args.dump_path, "model_best.pth.tar")
                )
            if val_acc_ema > best_acc_ema:
                best_acc_ema = val_acc_ema
                logger.info(f"🐯New Best Accuracy (EMA): {best_acc_ema:.2f}% at epoch {epoch}")
                shutil.copyfile(
                    os.path.join(args.dump_path, "checkpoint.pth.tar"),
                    os.path.join(args.dump_path, "model_best_ema.pth.tar")
                )

def train_one_epoch(train_loader, model, model_ema, optimizer, epoch, lr_schedule, scaler, log_priors):
    batch_time = AverageMeter()
    losses = AverageMeter()
    losses_swav = AverageMeter()
    losses_sup = AverageMeter()
    acc_meter = AverageMeter()

    model.train()
    end = time.time()

    for it, (inputs, targets) in enumerate(train_loader): 
        bs = inputs[0].size(0)
        
        # Update LR
        iteration = epoch * len(train_loader) + it
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr_schedule[iteration]

        # Normalize prototypes
        with torch.no_grad():
            w = model.module.prototypes.weight.data.clone()
            w = nn.functional.normalize(w, dim=1, p=2)
            model.module.prototypes.weight.copy_(w)

        targets = targets.cuda(non_blocking=True)

        global_crops = torch.cat([inputs[0], inputs[1]], dim=0).cuda(non_blocking=True)
        global_targets = torch.cat([targets, targets], dim=0)

        # Forward
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            mixed_input, target_a, target_b, lam = cmo_mixup(global_crops, global_targets, alpha=args.cmo_alpha)

            feat_sup = model.module.forward_backbone(mixed_input)
            logits_sup = model.module.classifier(feat_sup)

            logits_adj = logits_sup
            loss_sup = lam * F.cross_entropy(logits_adj, target_a) + \
                       (1 - lam) * F.cross_entropy(logits_adj, target_b)
            _, swav_logits, _ = model(inputs)
            
            loss_swav = 0
            for i, crop_id in enumerate(args.crops_for_assign): 
                with torch.no_grad():
                    out = swav_logits[bs * crop_id: bs * (crop_id + 1)].detach()
                    q = distributed_sinkhorn(out, args)[-bs:]
                
                subloss = 0
                for v in np.delete(np.arange(np.sum(args.nmb_crops)), crop_id):
                    x = swav_logits[bs * v: bs * (v + 1)] / args.temperature
                    subloss -= torch.mean(torch.sum(q * F.log_softmax(x, dim=1), dim=1))
                loss_swav += subloss / (np.sum(args.nmb_crops) - 1)
            loss_swav /= len(args.crops_for_assign)

            # Combined Loss
            loss = args.swav_weight * loss_swav + args.sup_weight * loss_sup

        # Backward
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if model_ema is not None:
            model_ema.update(model)
        acc = accuracy(logits_sup, target_a)[0] * lam + accuracy(logits_sup, target_b)[0] * (1-lam)
        
        losses.update(loss.item(), bs)
        losses_swav.update(loss_swav.item(), bs)
        losses_sup.update(loss_sup.item(), bs)
        acc_meter.update(acc.item(), bs)
        
        batch_time.update(time.time() - end)
        end = time.time()

        if it % 50 == 0:
            if args.rank == 0:
                logger.info(
                    f"Epoch[{epoch}][{it}] Time {batch_time.val:.2f} "
                    f"Total {losses.val:.3f} (CMO:{losses_sup.val:.3f} SwAV:{losses_swav.val:.3f}) "
                    f"Acc {acc_meter.val:.2f}"
                )
@torch.no_grad()
def validate(val_loader, model, args, shot_meter=None, use_tta=True):
    batch_time = AverageMeter()
    acc_meter = AverageMeter()
    if hasattr(model, 'eval'):
        model.eval()

    if shot_meter is not None:
        shot_meter.reset()
        
    end = time.time()

    for it, (images, targets) in enumerate(val_loader):
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        with torch.amp.autocast('cuda'):
            _, _, logits_1 = model([images])
            
            if use_tta:
                images_flip = images.flip(-1)
                _, _, logits_2 = model([images_flip])
                final_logits = (logits_1 + logits_2) / 2.0
            else:
                final_logits = logits_1
        if shot_meter is not None:
            shot_meter.update(final_logits, targets)

        acc1 = accuracy(final_logits, targets, topk=(1,))[0]
        acc1_tensor = torch.tensor([acc1.item()], device='cuda')
        dist.all_reduce(acc1_tensor) 
        acc1_val = acc1_tensor.item() / args.world_size

        acc_meter.update(acc1_val, images.size(0))
        batch_time.update(time.time() - end)
        end = time.time()

    if shot_meter is not None:
        many_acc, med_acc, few_acc, overall_acc = shot_meter.get_shot_stats()
        if args.rank == 0:
            logger.info(f"************** Validation Results **************")
            logger.info(f"  Overall Acc : {overall_acc:.2f}% (Meter: {acc_meter.avg:.2f}%)")
            logger.info(f"  Many (>100) : {many_acc:.2f}%")
            logger.info(f"  Med (20-100): {med_acc:.2f}%")
            logger.info(f"  Few (<20)   : {few_acc:.2f}%")
            logger.info(f"****************************************************************")
        return overall_acc
        
    if args.rank == 0:
        logger.info(f"************** Validation Results **************")
        logger.info(f"Top-1 Accuracy: {acc_meter.avg:.2f}%")
        logger.info(f"****************************************************************")

    return acc_meter.avg

@torch.no_grad()
def distributed_sinkhorn(out, args):
    Q = torch.exp(out / args.epsilon).t()
    B = Q.shape[1] * args.world_size
    K = Q.shape[0]
    sum_Q = torch.sum(Q)
    dist.all_reduce(sum_Q)
    Q /= sum_Q
    for it in range(args.sinkhorn_iterations):
        sum_of_rows = torch.sum(Q, dim=1, keepdim=True)
        dist.all_reduce(sum_of_rows)
        Q /= sum_of_rows
        Q /= K
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= B
    Q *= B
    return Q.t()



if __name__ == "__main__":
    main()