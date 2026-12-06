"""Backbone: AE + CRCLoss + setup_seed, copied VERBATIM from utils.py (SPEC §2 G8, §3).

Do not change anything in this file (SPEC §10: no backbone/loss changes).
`tests/test_crc_loss.py` checks it stays numerically identical to utils.py.
"""
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Fixed backbone hyperparameters (SPEC §2 G8). Never change.
TEM = 0.02
BS = 128
LR = 0.001


class AE(nn.Module):
    def __init__(self, input_dim):
        super(AE, self).__init__()

        # Find the nearest power of 2 to input_dim
        nearest_power_of_2 = 2 ** round(math.log2(input_dim))

        # Calculate the dimensions of the 2nd/4th layer and the 3rd layer.
        second_fourth_layer_size = nearest_power_of_2 // 2  # A half
        third_layer_size = nearest_power_of_2 // 4         # A quarter

        # Create encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, second_fourth_layer_size),
            nn.ReLU(),
            nn.Linear(second_fourth_layer_size, third_layer_size),
        )

        # Create decoder
        self.decoder = nn.Sequential(
            nn.ReLU(),
            nn.Linear(third_layer_size, second_fourth_layer_size),
            nn.ReLU(),
            nn.Linear(second_fourth_layer_size, input_dim),
        )

    def forward(self, x):
        encode = self.encoder(x)
        decode = self.decoder(encode)
        return encode, decode


class CRCLoss(nn.Module):
    def __init__(self, device, temperature=0.1, scale_by_temperature=True):
        super(CRCLoss, self).__init__()
        self.device = device
        self.temperature = temperature
        self.scale_by_temperature = scale_by_temperature

    def forward(self, features, labels=None, mask=None):
        features = F.normalize(features, p=2, dim=1)
        batch_size = features.shape[0]
        if labels is None:
            raise ValueError('Labels are required for CRCLoss')
        labels = labels.contiguous().view(-1, 1)
        if labels.shape[0] != batch_size:
            raise ValueError('Num of labels does not match num of features')
        normal_mask = labels.squeeze(1).eq(0)
        abnormal_mask = ~normal_mask
        if normal_mask.sum() == 0:          # original would give NaN here; never happens at bs=128
            return features.new_zeros((), requires_grad=True)

        logits = torch.matmul(features, features.T) / self.temperature
        # ORIGINAL behaviour: self-similarity set to 0 (not removed), so it stays among the positives
        eye = torch.eye(batch_size, device=features.device, dtype=torch.bool)
        logits_without_ii = logits.masked_fill(eye, 0.0)
        logits_normal_normal = logits_without_ii[normal_mask][:, normal_mask]
        logits_normal_abnormal = logits_without_ii[normal_mask][:, abnormal_mask]
        # CRC denominator: exp(pos) + sum over ALL normal-abnormal pairs (stable log form)
        log_denominator = torch.logaddexp(
            logits_normal_normal,
            torch.logsumexp(logits_normal_abnormal.reshape(-1), dim=0),
        )
        log_probs = logits_normal_normal - log_denominator

        loss = -log_probs
        if self.scale_by_temperature:
            loss *= self.temperature
        loss = loss.mean()
        return loss


def setup_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
