import torch
import torch.nn as nn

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

class DCNNs(nn.Module):
    def __init__(self, num_layers, in_channels1, in_channels2, conv_output_channels, kernel_sizes):
        super(DCNNs, self).__init__()
        self.conv_layers1 = self._make_conv_layers(num_layers, in_channels1, conv_output_channels, kernel_sizes)
        self.conv_layers2 = self._make_conv_layers(num_layers, in_channels2, conv_output_channels, kernel_sizes)
        self.conv2d1 = nn.Conv2d(1, 8, kernel_size=(3, 3), padding=1)
        self.bn2d1 = nn.BatchNorm2d(8)
        self.prelu2d1 = nn.PReLU()
        self.conv2d2 = nn.Conv2d(8, 16, kernel_size=(3, 3), padding=1)
        self.bn2d2 = nn.BatchNorm2d(16)
        self.prelu2d2 = nn.PReLU()

    def _make_conv_layers(self, num_layers, in_channels, out_channels_list, kernel_sizes):
        layers = nn.ModuleList()
        for i in range(num_layers):
            dilation_rate = 2**i
            layers.append(ConvBlock(in_channels, out_channels_list[i], kernel_sizes[i], dilation=dilation_rate))
            in_channels = out_channels_list[i]
        return layers

    def forward(self, x1, x2, x3):
        x1 = self._apply_conv_layers(self.conv_layers1, x1)
        x2 = self._apply_conv_layers(self.conv_layers2, x2)
        x3 = self.prelu2d1(self.bn2d1(self.conv2d1(x3.unsqueeze(1))))
        x3 = self.prelu2d2(self.bn2d2(self.conv2d2(x3)))
        x3 = x3.view(x3.size(0), x3.size(1), -1)
        return x1, x2, x3

    def _apply_conv_layers(self, layers, x):
        for layer in layers:
            x = layer(x)
        return x 