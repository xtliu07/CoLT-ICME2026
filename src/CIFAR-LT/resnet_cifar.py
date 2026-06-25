#resnet_cifar.py


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )

def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)

# ==========================================
# Blocks for ResNet32 (CIFAR specific)
# ==========================================
class BasicBlock_s(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, option='A'):
        super(BasicBlock_s, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            if option == 'A':
                # CIFAR10 ResNet paper uses option A.
                self.shortcut = LambdaLayer(lambda x:
                                            F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, planes // 4, planes // 4), "constant",
                                                  0))
            elif option == 'B':
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(self.expansion * planes)
                )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

# ==========================================
# Blocks for ResNet18/34/50
# ==========================================
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class MultiPrototypes(nn.Module):
    def __init__(self, output_dim, nmb_prototypes):
        super(MultiPrototypes, self).__init__()
        self.nmb_heads = len(nmb_prototypes)
        for i, k in enumerate(nmb_prototypes):
            self.add_module("prototypes" + str(i), nn.Linear(output_dim, k, bias=False))

    def forward(self, x):
        out = []
        for i in range(self.nmb_heads):
            out.append(getattr(self, "prototypes" + str(i))(x))
        return out

# ==========================================
# SwAV ResNet Base Logic (Shared methods)
# ==========================================
class SwAVHeadMixin:
    """
    Mixin class to handle SwAV Projection Head and Forward logic.
    """
    def _build_head(self, num_out_filters, output_dim, hidden_mlp, nmb_prototypes, normalize):
        self.l2norm = normalize

        # Projection Head
        if output_dim == 0:
            self.projection_head = None
        elif hidden_mlp == 0:
            self.projection_head = nn.Linear(num_out_filters, output_dim)
        else:
            self.projection_head = nn.Sequential(
                nn.Linear(num_out_filters, hidden_mlp),
                nn.BatchNorm1d(hidden_mlp),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_mlp, output_dim),
            )

        # Prototype Layer
        self.prototypes = None
        if isinstance(nmb_prototypes, list):
            self.prototypes = MultiPrototypes(output_dim, nmb_prototypes)
        elif nmb_prototypes > 0:
            self.prototypes = nn.Linear(output_dim, nmb_prototypes, bias=False)

    def forward_head(self, x):
        if self.projection_head is not None:
            x = self.projection_head(x)

        if self.l2norm:
            x = nn.functional.normalize(x, dim=1, p=2)

        if self.prototypes is not None:
            return x, self.prototypes(x)
        return x

    def forward_multicrop(self, inputs):
        # Handle list of inputs (Multi-Crop strategy)
        if not isinstance(inputs, list):
            inputs = [inputs]
        
        # Calculate indices to split the batch based on resolution
        idx_crops = torch.cumsum(torch.unique_consecutive(
            torch.tensor([inp.shape[-1] for inp in inputs]),
            return_counts=True,
        )[1], 0)
        
        start_idx = 0
        output = None
        
        for end_idx in idx_crops:
            # Concatenate images of the same resolution
            _out = self.forward_backbone(torch.cat(inputs[start_idx: end_idx]).cuda(non_blocking=True))
            if start_idx == 0:
                output = _out
            else:
                output = torch.cat((output, _out))
            start_idx = end_idx
        
        return self.forward_head(output)


# ==========================================
# ResNet32 (CIFAR Specialized)
# ==========================================
class ResNetCifar32(nn.Module, SwAVHeadMixin):
    def __init__(self, block, num_blocks, nf=64, 
                 output_dim=128, hidden_mlp=2048, nmb_prototypes=3000, normalize=True, eval_mode=False,num_classes=10):
        super(ResNetCifar32, self).__init__()
        self.in_planes = nf
        self.eval_mode = eval_mode

        # CIFAR Stem: 3x3 conv, stride 1, no MaxPool
        self.conv1 = nn.Conv2d(3, self.in_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_planes)
        
        self.layer1 = self._make_layer(block, 1 * nf, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 2 * nf, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 4 * nf, num_blocks[2], stride=2)
        
        num_out_filters = 4 * nf * block.expansion
        self.fc = nn.Linear(num_out_filters, num_classes)
        # Build SwAV specific heads
        self._build_head(num_out_filters, output_dim, hidden_mlp, nmb_prototypes, normalize)

        # Init weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward_backbone(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, out.size()[3]) # Adaptive AvgPool
        feature = out.view(out.size(0), -1)
        return feature
    def forward_classifier(self, x):
        feats = self.forward_backbone(x)
        return self.fc(feats)

    def forward(self, inputs):
        if self.eval_mode:
            return self.forward_backbone(inputs)
        return self.forward_multicrop(inputs)


# ==========================================
# ResNet18/50 (Standard Structure adapted for CIFAR)
# ==========================================
class ResNetCifar(nn.Module, SwAVHeadMixin):
    def __init__(self, block, layers, 
                 output_dim=128, hidden_mlp=2048, nmb_prototypes=3000, normalize=True, eval_mode=False,num_classes=10):
        super(ResNetCifar, self).__init__()
        self.inplanes = 64
        self.eval_mode = eval_mode

        # CIFAR Stem: 3x3 conv, stride 1, no MaxPool
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # Note: No MaxPool2d here for CIFAR
        
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        num_out_filters = 512 * block.expansion
        self.fc = nn.Linear(num_out_filters, num_classes)
        # Build SwAV specific heads
        self._build_head(num_out_filters, output_dim, hidden_mlp, nmb_prototypes, normalize)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)
    def forward_classifier(self, x):
        feats = self.forward_backbone(x)
        return self.fc(feats)

    def forward_backbone(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        # No maxpool
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        if self.eval_mode:
            return x

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def forward(self, inputs):
        if self.eval_mode:
            return self.forward_backbone(inputs)
        return self.forward_multicrop(inputs)


# ==========================================
# Factory Functions
# ==========================================

def resnet32(num_classes=10, **kwargs):
    return ResNetCifar32(BasicBlock_s, [5, 5, 5], nf=64, num_classes=num_classes, **kwargs)

def resnet50(num_classes=10, **kwargs):
    return ResNetCifar(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, **kwargs)

def resnet18(**kwargs):
    """
    Constructs a ResNet-18 model for CIFAR.
    """
    return ResNetCifar(BasicBlock, [2, 2, 2, 2], **kwargs)
