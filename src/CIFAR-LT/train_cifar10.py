# train_cifar10.py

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
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import WeightedRandomSampler
from torch.utils.data import RandomSampler
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.cuda.amp import GradScaler

from utils import (
    bool_flag,
    initialize_exp,
    restart_from_checkpoint,
    fix_random_seeds,
    AverageMeter,
    accuracy,
)

from multicropdataset import LongTailMultiCropCIFAR10, LongTailMultiCropCIFAR100
import resnet_cifar as resnet_models

logger = getLogger()

parser = argparse.ArgumentParser(description="SwAV + CMO + LADE + TTA for CIFAR-10-LT")

#########################
#### data parameters ####
#########################
parser.add_argument("--data_path", type=str, default="./data", help="path to dataset repository")
parser.add_argument('--dataset', default='cifar10', type=str, choices=['cifar10', 'cifar100'])
parser.add_argument('--imb_type', default="exp", type=str, help='imbalance type')
parser.add_argument('--imb_factor', default=0.01, type=float, help='imbalance factor')
parser.add_argument("--nmb_crops", type=int, default=[2, 6], nargs="+", help="list of number of crops")
parser.add_argument("--size_crops", type=int, default=[32, 16], nargs="+", help="crops resolutions")
parser.add_argument("--min_scale_crops", type=float, default=[0.5, 0.2], nargs="+", help="argument in RandomResizedCrop")
parser.add_argument("--max_scale_crops", type=float, default=[1.0, 0.5], nargs="+", help="argument in RandomResizedCrop")

#########################
## swav specific params #
#########################
parser.add_argument("--crops_for_assign", type=int, nargs="+", default=[0, 1], help="list of crops id used for computing assignments")
parser.add_argument("--temperature", default=0.1, type=float, help="temperature parameter in training loss")
parser.add_argument("--epsilon", default=0.05, type=float, help="regularization parameter for Sinkhorn-Knopp algorithm")
parser.add_argument("--sinkhorn_iterations", default=3, type=int, help="number of iterations in Sinkhorn-Knopp algorithm")
parser.add_argument("--feat_dim", default=128, type=int, help="feature dimension")
parser.add_argument("--nmb_prototypes", default=100, type=int, help="number of prototypes")
parser.add_argument("--queue_length", type=int, default=1024, help="length of the queue")
parser.add_argument("--epoch_queue_starts", type=int, default=15, help="from this epoch, we start using a queue")

#########################
#### optim parameters ###
#########################
parser.add_argument("--epochs", default=400, type=int, help="number of total epochs to run")
parser.add_argument("--batch_size", default=256, type=int, help="batch size per gpu")
parser.add_argument("--base_lr", default=0.13, type=float, help="base learning rate")
parser.add_argument("--final_lr", type=float, default=0.002, help="final learning rate")
parser.add_argument("--freeze_prototypes_niters", default=505, type=int, help="freeze the prototypes during this many iterations from the start")
parser.add_argument("--wd", default=5e-4, type=float, help="weight decay")
parser.add_argument("--warmup_epochs", default=20, type=int, help="number of warmup epochs")
parser.add_argument("--start_warmup", default=0, type=float, help="initial warmup learning rate")

#########################
#### Strategy Params  ###
#########################
parser.add_argument("--sampler_q", default=0.5, type=float, help="0.0=Original(LT), 1.0=Balanced, 0.5=Sqrt(Recommended)")
parser.add_argument("--cmo_alpha", default=0.5, type=float, help="Beta distribution parameter for CMO")
parser.add_argument("--lambda_sup", default=1.5, type=float, help="Weight for Supervised CMO Loss")
parser.add_argument("--lade_tau", default=1.0, type=float, help="Tau for Logit Adjustment")

#########################
#### other parameters ###
#########################
parser.add_argument("--arch", default="resnet32", type=str, help="convnet architecture")
parser.add_argument("--hidden_mlp", default=2048, type=int, help="hidden layer dimension in projection head")
parser.add_argument("--workers", default=8, type=int, help="number of data loading workers")
parser.add_argument("--checkpoint_freq", type=int, default=50, help="Save the model periodically")
parser.add_argument("--use_fp16", type=bool_flag, default=True, help="whether to train with mixed precision or not")
parser.add_argument("--dump_path", type=str, default="./experiments", help="experiment dump path")
parser.add_argument("--seed", type=int, default=31, help="seed")
parser.add_argument("--load_model", type=bool_flag, default=False, help="load model from checkpoint")


def get_smoothed_sampler(dataset, q=0.5):
    targets = np.array(dataset.targets)
    class_counts = np.bincount(targets)
    class_counts = np.maximum(class_counts, 1)
    class_weights = 1. / np.power(class_counts, q)
    sample_weights = class_weights[targets]
    
    # sampler = WeightedRandomSampler(
    #     weights=sample_weights,
    #     num_samples=len(sample_weights),
    #     replacement=True
    # )

    sampler = RandomSampler(
        data_source=dataset,
        replacement=False 
    )
    return sampler


def cmo_mixup(batch_images, batch_labels, alpha=1.0):
    batch_size = batch_images.size(0)
    lam = np.random.beta(alpha, alpha)
    
    rand_index = torch.randperm(batch_size).to(batch_images.device)
    target_a = batch_labels
    target_b = batch_labels[rand_index]
    
    W, H = batch_images.size(2), batch_images.size(3)
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    new_images = batch_images.clone()
    new_images[:, :, bbx1:bbx2, bby1:bby2] = batch_images[rand_index, :, bbx1:bbx2, bby1:bby2]
    
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    
    return new_images, target_a, target_b, lam


def main():
    global args
    args = parser.parse_args()
    args.world_size = 1
    args.rank = 0
    fix_random_seeds(args.seed)
    logger, training_stats = initialize_exp(args, "epoch", "loss", "loss_swav", "loss_sup")

    # ============ 1. Build Training Data ============
    DatasetClass = LongTailMultiCropCIFAR100 if args.dataset == 'cifar100' else LongTailMultiCropCIFAR10
    train_dataset = DatasetClass(
        root=args.data_path,
        size_crops=args.size_crops,
        nmb_crops=args.nmb_crops,
        min_scale_crops=args.min_scale_crops,
        max_scale_crops=args.max_scale_crops,
        imb_type=args.imb_type,
        imb_factor=args.imb_factor,
        train=True, download=True, return_index=True 
    )
    print(f"Training dataset size: {len(train_dataset)}")
    sampler = get_smoothed_sampler(train_dataset, q=args.sampler_q)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, num_workers=args.workers,
        pin_memory=True, drop_last=True, sampler=sampler
    )
    
    cls_num_list = train_dataset.get_cls_num_list()
    cls_priors = np.array(cls_num_list) / sum(cls_num_list) 
    log_priors = torch.from_numpy(np.log(cls_priors)).cuda().float()
    
    logger.info(f"Class Distribution: {cls_num_list}")
    logger.info(f"Logit Adjustment Initialized. Log Priors: {log_priors.cpu().numpy()}")

    # ============ 2. Build Validation Data ============
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    ])
    
    if args.dataset == 'cifar10':
        val_dataset = datasets.CIFAR10(root=args.data_path, train=False, transform=val_transform, download=True)
        num_classes = 10
    else:
        val_dataset = datasets.CIFAR100(root=args.data_path, train=False, transform=val_transform, download=True)
        num_classes = 100
    print(f"Validation dataset size: {len(val_dataset)}")
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True
    )

    # ============ 3. Build Model ============
    model = resnet_models.__dict__[args.arch](
        output_dim=args.feat_dim,
        hidden_mlp=args.hidden_mlp,
        nmb_prototypes=args.nmb_prototypes,
        normalize=True,
        num_classes=num_classes 
    ).cuda()
    
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=args.wd,
    )

    # LR Schedule
    warmup_lr_schedule = np.linspace(args.start_warmup, args.base_lr, len(train_loader) * args.warmup_epochs)
    iters = np.arange(len(train_loader) * (args.epochs - args.warmup_epochs))
    cosine_lr_schedule = np.array([args.final_lr + 0.5 * (args.base_lr - args.final_lr) * (1 + \
                         math.cos(math.pi * t / (len(train_loader) * (args.epochs - args.warmup_epochs)))) for t in iters])
    lr_schedule = np.concatenate((warmup_lr_schedule, cosine_lr_schedule))

    scaler = GradScaler() if args.use_fp16 else None

    # Resume & Queue
    to_restore = {"epoch": 0}
    if args.load_model:
        restart_from_checkpoint(
            os.path.join(args.dump_path, "checkpoint.pth.tar"),
            run_variables=to_restore,
            state_dict=model,
            optimizer=optimizer,
            amp=scaler,
        )
    start_epoch = to_restore["epoch"]

    queue = None
    queue_path = os.path.join(args.dump_path, "queue.pth")
    if os.path.isfile(queue_path):
        queue = torch.load(queue_path)["queue"]
    
    if args.queue_length > 0:
        args.queue_length -= args.queue_length % args.batch_size

    cudnn.benchmark = True

    # ============ 6. Training Loop ============
    best_acc = 0.0

    for epoch in range(start_epoch, args.epochs):
        
        # Init Queue
        if args.queue_length > 0 and epoch >= args.epoch_queue_starts and queue is None:
            queue = torch.zeros(len(args.crops_for_assign), args.queue_length, args.feat_dim).cuda()

        # --- Train Step ---
        scores, queue = train(train_loader, model, optimizer, epoch, lr_schedule, queue, scaler, log_priors)
        
        # --- Validation Step ---
        val_acc, val_loss = validate(val_loader, model)
        
        training_stats.update(scores) 
        
        logger.info(
            f"Epoch {epoch}: "
            f"Loss {scores[1]:.4f} (SwAV {scores[2]:.4f}, Sup {scores[3]:.4f}) | "
            f"Val Acc {val_acc:.2f}% | Best {best_acc:.2f}%"
        )

        save_dict = {
            "epoch": epoch + 1,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        if scaler is not None: save_dict["amp"] = scaler.state_dict()
            
        torch.save(save_dict, os.path.join(args.dump_path, "checkpoint.pth.tar"))
        
        if epoch % args.checkpoint_freq == 0:
            shutil.copyfile(
                os.path.join(args.dump_path, "checkpoint.pth.tar"),
                os.path.join(args.dump_path, "ckp-" + str(epoch) + ".pth"),
            )
            
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(save_dict, os.path.join(args.dump_path, "best_checkpoint.pth.tar"))
            logger.info(f"🐱 New Best Accuracy: {best_acc:.2f}%")

        if queue is not None:
            torch.save({"queue": queue}, queue_path)
    print("CE_only")


def train(train_loader, model, optimizer, epoch, lr_schedule, queue, scaler, log_priors):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_swav = AverageMeter()
    losses_sup = AverageMeter()

    model.train()
    use_the_queue = False
    end = time.time()
    
    for it, (indices, inputs, targets) in enumerate(train_loader):
        data_time.update(time.time() - end)
        swav_inputs = inputs[:-1]
        sup_input = inputs[-1].cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)
        bs = sup_input.size(0)

        # LR update
        iteration = epoch * len(train_loader) + it
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr_schedule[iteration]

        # Prototypes update
        with torch.no_grad():
            w = model.prototypes.weight.data.clone()
            w = nn.functional.normalize(w, dim=1, p=2)
            model.prototypes.weight.copy_(w)

        optimizer.zero_grad()

        # Branch 1: SwAV Loss
        loss_swav = 0
        with torch.amp.autocast('cuda', enabled=(scaler is not None)):
            embedding, output = model.forward_multicrop(swav_inputs)
            embedding = embedding.detach()

            for i, crop_id in enumerate(args.crops_for_assign):
                with torch.no_grad():
                    out = output[bs * crop_id: bs * (crop_id + 1)].detach()
                    if queue is not None:
                        if use_the_queue or not torch.all(queue[i, -1, :] == 0):
                            use_the_queue = True
                            out = torch.cat((torch.mm(queue[i], model.prototypes.weight.t()), out))
                        queue[i, bs:] = queue[i, :-bs].clone()
                        queue[i, :bs] = embedding[crop_id * bs: (crop_id + 1) * bs]
                    q = local_sinkhorn(out)[-bs:]

                subloss = 0
                for v in np.delete(np.arange(len(swav_inputs)), crop_id):
                    x = output[bs * v: bs * (v + 1)] / args.temperature
                    subloss -= torch.mean(torch.sum(q * F.log_softmax(x, dim=1), dim=1))
                loss_swav += subloss / (len(swav_inputs) - 1)
            loss_swav /= len(args.crops_for_assign)

        loss_sup = torch.tensor(0.0).cuda()
        with torch.amp.autocast('cuda', enabled=(scaler is not None)):

            mixed_input, target_a, target_b, lam = cmo_mixup(sup_input, targets, alpha=args.cmo_alpha)
            logits_sup = model.forward_classifier(mixed_input)
            adjusted_logits = logits_sup + args.lade_tau * log_priors
            loss_sup = lam * F.cross_entropy(adjusted_logits, target_a) + \
                       (1 - lam) * F.cross_entropy(adjusted_logits, target_b)

        total_loss = loss_sup

        if scaler is not None:
            scaler.scale(total_loss).backward()
            if iteration < args.freeze_prototypes_niters:
                for name, p in model.named_parameters():
                    if "prototypes" in name: p.grad = None     
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            if iteration < args.freeze_prototypes_niters:
                for name, p in model.named_parameters():
                    if "prototypes" in name: p.grad = None 
            optimizer.step()

        losses.update(total_loss.item(), bs)
        losses_swav.update(loss_swav.item(), bs)
        losses_sup.update(loss_sup.item(), bs)
        batch_time.update(time.time() - end)
        end = time.time()
        
        if it % 50 == 0:
            logger.info(f"Epoch: [{epoch}][{it}] Loss {losses.val:.4f} (SwAV {losses_swav.val:.4f}, Sup {losses_sup.val:.4f})")
            
    return (epoch, losses.avg, losses_swav.avg, losses_sup.avg), queue


@torch.no_grad()
def validate(val_loader, model):
    model.eval()
    losses = AverageMeter()
    top1 = AverageMeter()
    criterion = nn.CrossEntropyLoss()

    for images, target in val_loader:
        images = images.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        output_orig = model.forward_classifier(images)
        images_flip = torch.flip(images, dims=[3]) # N, C, H, W -> dim 3 is Width
        output_flip = model.forward_classifier(images_flip)
        output = (output_orig + output_flip) / 2.0
        
        loss = criterion(output, target)
        acc1 = accuracy(output, target, topk=(1,))[0]
        
        losses.update(loss.item(), images.size(0))
        top1.update(acc1.item(), images.size(0))

    return top1.avg, losses.avg


@torch.no_grad()
def local_sinkhorn(out):
    Q = torch.exp(out / args.epsilon).t()
    B = Q.shape[1]
    K = Q.shape[0]
    sum_Q = torch.sum(Q)
    Q /= sum_Q

    for it in range(args.sinkhorn_iterations):
        sum_of_rows = torch.sum(Q, dim=1, keepdim=True)
        Q /= sum_of_rows
        Q /= K
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= B

    Q *= B
    return Q.t()


if __name__ == "__main__":
    main()
