import torch
import torch.nn.functional as F
import torch.nn as nn
import yaml
from typing import Dict, Any
from models.DCNNs import DCNNs
from models.MHSM import MHSM
from models.FCNNs import FCNNs
from utils.LitAuto import LitAuto

with open("D:\scientific_research\my_paper2\paper2_code\config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super(ConvBlock, self).__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_channels)
        self.prelu = nn.PReLU()

    def forward(self, x):
        x = self.bn(self.conv(x))
        x = self.prelu(x)
        return x


class RNASeqClassifier(nn.Module):
    def __init__(self, num_layers=2, num_heads=4, drop_out=0.2, in_channels1=4, in_channels2=3):
        super(RNASeqClassifier, self).__init__()
        base = num_heads * 8
        conv_output_channels = [base * (2 ** i) for i in range(num_layers)]
        kernel_sizes = [3 + 2 * i for i in range(num_layers)]
        self.dcnns = DCNNs(num_layers, in_channels1, in_channels2, conv_output_channels, kernel_sizes)
        self.mhsm = MHSM(conv_output_channels[-1], conv_output_channels[-1], 16, num_heads)
        self.fcnns = FCNNs(2 * conv_output_channels[-1] + 16, [128, 64, 32, 16, 8, 4, 2], drop_out)

    def forward(self, x1, x2, x3):
        x1, x2, x3 = self.dcnns(x1, x2, x3)
        x1 = x1.permute(0, 2, 1)
        x2 = x2.permute(0, 2, 1)
        x3 = x3.permute(0, 2, 1)
        x1, x2, x3 = self.mhsm(x1, x2, x3)
        x1 = torch.mean(x1, dim=1)
        x2 = torch.mean(x2, dim=1)
        x3 = torch.mean(x3, dim=1)
        x = torch.cat((x1, x2, x3), dim=1)
        x = self.fcnns(x)
        return x

    @staticmethod
    def get_model_params():
        model_params = dict(num_layers=2, num_heads=4)
        return model_params

    @staticmethod
    def get_hparams() -> Dict[str, Any]:
        hparams = dict(batchsize=config['batchsize'], lr=config['lr'], patience=config['patience'], monitor=config['monitor'], name='FusDRM_m5C', max_epochs=config['epoch'], model_type=LitAuto)
        return hparams