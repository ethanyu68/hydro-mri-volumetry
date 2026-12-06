"""DenseNet encoder-decoder for CSF / brain segmentation of infant T2-weighted MRI, trained and run inside nnU-Net v2.

This single file holds the network and the nnU-Net trainer. Copy or symlink it into
nnunetv2/training/nnUNetTrainer/variants/ (scripts/install_trainer.sh does this) so that nnU-Net can find the trainer
by name:  nnUNetv2_train <dataset> 2d 0 -tr nnUNetTrainerDenseNet

Model
  - DenseNet encoder (3 dense blocks of 4 layers, growth rate 32) and DenseNet decoder (3 dense blocks of 4 layers)
    with skip connections; 3.75M parameters.
  - Input: one T2 channel, intensity-normalised per slice to [0, 1] (see hydroseg_preprocess.normalize_intensity),
    repeated into 3 channels with ImageNet mean / std: [(x-0.485)/0.229, (x-0.456)/0.224, (x-0.406)/0.225].
  - Output: 3 classes (0 background, 1 CSF, 2 brain parenchyma).
  - Deep supervision: 1x1 output heads on the decoder features at 1/2, 1/4 and 1/8 resolution (training only).
Training (everything else is nnU-Net's default 2D pipeline)
  - Random (Kaiming) initialisation, no pre-training.
  - SGD, Nesterov momentum 0.99, weight decay 3e-5, initial learning rate 1e-2.
  - Learning rate: linear warm-up from 1e-2/50 to 1e-2 over the first 50 epochs, then polynomial decay (exponent 0.9).
  - 1000 epochs x 250 iterations, batch size 8, Dice + cross-entropy loss with deep supervision.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


# ----------------------------------------------------------------------------------------------------------------------
# Network
# (module and attribute names are kept identical to the code used for the paper, so its checkpoints load unchanged)
# ----------------------------------------------------------------------------------------------------------------------
class _DenseLayer(nn.Sequential):
    def __init__(self, num_input_features, growth_rate, bn_size, dilation=1):
        super().__init__()
        self.add_module('norm1', nn.BatchNorm2d(num_input_features))
        self.add_module('relu1', nn.ReLU(inplace=True))
        self.add_module('conv1', nn.Conv2d(num_input_features, bn_size * growth_rate, kernel_size=1, stride=1, bias=False))
        self.add_module('norm2', nn.BatchNorm2d(bn_size * growth_rate))
        self.add_module('relu2', nn.ReLU(inplace=True))
        self.add_module('conv2', nn.Conv2d(bn_size * growth_rate, growth_rate, kernel_size=3, stride=1,
                                           padding=dilation, dilation=dilation, bias=False))

    def forward(self, *prev_features):
        bottleneck = self.conv1(self.relu1(self.norm1(torch.cat(prev_features, 1))))
        return self.conv2(self.relu2(self.norm2(bottleneck)))


class _DenseBlock(nn.Module):
    """num_layers dense layers followed by a 1x1 convolution to num_output_features channels."""
    def __init__(self, num_layers, num_input_features, num_output_features, dilation=1, bn_size=4, growth_rate=32):
        super().__init__()
        for i in range(num_layers):
            self.add_module('denselayer%d' % (i + 1), _DenseLayer(num_input_features + i * growth_rate, growth_rate,
                                                                  bn_size, dilation))
        self.add_module('trans', nn.Conv2d(num_input_features + num_layers * growth_rate, num_output_features,
                                           kernel_size=(1, 1), stride=(1, 1)))

    def forward(self, x):
        features = [x]
        for name, layer in self.named_children():
            if name != 'trans':
                features.append(layer(*features))
        return self.trans(torch.cat(features, 1))


class TransitionBlockEncoder(nn.Module):
    """BN-ReLU-1x1 conv, then 2x2 max pooling."""
    def __init__(self, in_planes, out_planes):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.ConvTranspose2d(in_planes, out_planes, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0), bias=False)
        self.pool1 = nn.MaxPool2d(2, stride=2)

    def forward(self, x):
        return self.pool1(self.conv1(self.relu(self.bn1(x))))


class TransitionBlockDecoder(nn.Module):
    """BN-ReLU-1x1 conv, then 2x upsampling (nearest, or bilinear for the last block)."""
    def __init__(self, in_planes, out_planes, cubic=False):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.ConvTranspose2d(in_planes, out_planes, kernel_size=1, stride=1, padding=0, bias=False)
        self.cubic = cubic

    def forward(self, x):
        out = self.conv1(self.relu(self.bn1(x)))
        if self.cubic:
            return F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=True)
        return F.interpolate(out, scale_factor=2, mode='nearest')


class Encoder(nn.Module):
    def __init__(self, inter_planes=(128, 256, 512), block_config=(4, 4, 4), growth_rate=32):
        super().__init__()
        self.conv0 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)  # DenseNet-121 stem
        self.pool0 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.dense1 = _DenseBlock(block_config[0], 64, inter_planes[0], dilation=1, growth_rate=growth_rate)
        self.trans1 = TransitionBlockEncoder(inter_planes[0], inter_planes[1])
        self.dense2 = _DenseBlock(block_config[1], inter_planes[1], inter_planes[1], dilation=2, growth_rate=growth_rate)
        self.trans2 = TransitionBlockEncoder(inter_planes[1], inter_planes[2])
        self.dense3 = _DenseBlock(block_config[2], inter_planes[2], inter_planes[2], dilation=2, growth_rate=growth_rate)

    def forward(self, x):
        out0 = self.dense1(self.pool0(self.conv0(x)))   # 1/4
        out1 = self.dense2(self.trans1(out0))           # 1/8
        out2 = self.dense3(self.trans2(out1))           # 1/16
        return out0, out1, out2


class Decoder(nn.Module):
    def __init__(self, in_planes=512, inter_planes=(256, 128), out_planes=32, block_config=(4, 4, 4), growth_rate=32):
        super().__init__()
        self.TransDecoder0 = TransitionBlockDecoder(in_planes, 512)
        n = 512
        self.DenseDecoder0 = _DenseBlock(block_config[0], n + inter_planes[0], (n + block_config[0] * growth_rate) // 2,
                                         dilation=2, growth_rate=growth_rate)
        n = (n + block_config[0] * growth_rate) // 2
        self.TransDecoder1 = TransitionBlockDecoder(n, n)
        self.DenseDecoder1 = _DenseBlock(block_config[1], n + inter_planes[1], (n + block_config[1] * growth_rate) // 2,
                                         growth_rate=growth_rate)
        n = (n + block_config[1] * growth_rate) // 2
        self.TransDecoder2 = TransitionBlockDecoder(n, n)
        self.DenseDecoder2 = _DenseBlock(block_config[2], n, (n + block_config[2] * growth_rate) // 2,
                                         growth_rate=growth_rate)
        n = (n + block_config[2] * growth_rate) // 2
        self.TransDecoder3 = TransitionBlockDecoder(n, out_planes, cubic=True)
        self.deep_supervision = True  # toggled by nnU-Net

    def forward(self, x0, x1, x2):
        out30 = self.TransDecoder0(x2)                                                   # 1/8
        out40 = self.TransDecoder1(self.DenseDecoder0(torch.cat([x1, out30], 1)))        # 1/4
        out50 = self.TransDecoder2(self.DenseDecoder1(torch.cat([x0, out40], 1)))        # 1/2
        out = self.TransDecoder3(self.DenseDecoder2(out50))                              # 1/1
        return out, out30, out40, out50


class DenseNetSeg(nn.Module):
    def __init__(self, num_classes, block_config=((4, 4, 4), (4, 4, 4)), growth_rate=32):
        super().__init__()
        self.encoder = Encoder((128, 256, 512), block_config[0], growth_rate)
        self.decoder = Decoder(512, (256, 128), 32, block_config[1], growth_rate)
        self.conv_out = nn.Conv2d(32, num_classes, kernel_size=(3, 3), stride=(1, 1), padding=1)


def init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


class DenseNetUNet(nn.Module):
    """DenseNetSeg plus the deep-supervision heads, in the form nnU-Net expects (forward returns a list while training)."""
    def __init__(self, num_classes, deep_supervision=True):
        super().__init__()
        self.dtv = DenseNetSeg(num_classes)
        self.dtv.apply(init_weights)
        self.dtv.eval()
        with torch.no_grad():  # channel counts of the decoder features
            _, o30, o40, o50 = self.dtv.decoder(*self.dtv.encoder(torch.zeros(1, 3, 64, 64)))
        self.dtv.train()
        self.heads = nn.ModuleList(nn.Conv2d(o.shape[1], num_classes, 1) for o in (o50, o40, o30))
        self.heads.apply(init_weights)
        self.dtv.decoder.deep_supervision = deep_supervision

    @property
    def decoder(self):  # nnU-Net sets decoder.deep_supervision
        return self.dtv.decoder

    def forward(self, x):
        img = x[:, 0:1]  # T2, normalised to [0, 1]
        x = torch.cat([(img - 0.485) / 0.229, (img - 0.456) / 0.224, (img - 0.406) / 0.225], 1)
        out, o30, o40, o50 = self.dtv.decoder(*self.dtv.encoder(x))
        logits = self.dtv.conv_out(out)
        if self.dtv.decoder.deep_supervision:
            return [logits, self.heads[0](o50), self.heads[1](o40), self.heads[2](o30)]
        return logits


# ----------------------------------------------------------------------------------------------------------------------
# Learning-rate schedule
# ----------------------------------------------------------------------------------------------------------------------
class WarmupPolyLR(torch.optim.lr_scheduler._LRScheduler):
    """Linear warm-up from initial_lr/W to initial_lr over the first W epochs, then poly decay over the remaining ones."""
    def __init__(self, optimizer, initial_lr, max_steps, warmup=50, exponent=0.9):
        self.initial_lr, self.max_steps, self.warmup, self.exponent, self.ctr = initial_lr, max_steps, warmup, exponent, 0
        super().__init__(optimizer, -1)

    def step(self, current_step=None):
        if current_step is None or current_step == -1:
            current_step = self.ctr
            self.ctr += 1
        if current_step < self.warmup:
            lr = self.initial_lr * (current_step + 1) / self.warmup
        else:
            lr = self.initial_lr * (1 - (current_step - self.warmup) / (self.max_steps - self.warmup)) ** self.exponent
        for g in self.optimizer.param_groups:
            g['lr'] = lr
        self._last_lr = [g['lr'] for g in self.optimizer.param_groups]

    def get_last_lr(self):
        return self._last_lr


# ----------------------------------------------------------------------------------------------------------------------
# Trainer
# ----------------------------------------------------------------------------------------------------------------------
class nnUNetTrainerDenseNet(nnUNetTrainer):
    WARMUP = 50

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        return DenseNetUNet(num_output_channels, enable_deep_supervision)

    def _set_batch_size_and_oversample(self):
        super()._set_batch_size_and_oversample()
        self.batch_size = 8  # fits a 24 GB GPU with 512 x 448 patches

    def _get_deep_supervision_scales(self):  # full, 1/2, 1/4, 1/8 resolution
        return [[1, 1], [0.5, 0.5], [0.25, 0.25], [0.125, 0.125]] if self.enable_deep_supervision else None

    def _do_i_compile(self):
        return False

    def configure_optimizers(self):
        opt = torch.optim.SGD(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,
                              momentum=0.99, nesterov=True)
        return opt, WarmupPolyLR(opt, self.initial_lr, self.num_epochs, self.WARMUP)

    def on_epoch_end(self):
        """Stops the run at the first non-finite training loss instead of training on silently."""
        lg = getattr(self.logger, 'local_logger', self.logger)
        loss = lg.my_fantastic_logging['train_losses'][-1]
        super().on_epoch_end()
        if not math.isfinite(loss):
            raise RuntimeError(f'training loss is {loss} at epoch {self.current_epoch - 1}; stopping')


class nnUNetTrainerDenseNet_smoke(nnUNetTrainerDenseNet):
    """2 short epochs, to check that the installation works. Not for real training."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs, self.num_iterations_per_epoch, self.num_val_iterations_per_epoch, self.WARMUP = 2, 5, 2, 1
