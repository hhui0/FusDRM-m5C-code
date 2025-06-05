import torch
import torch.nn as nn

class FCNNs(nn.Module):
    def __init__(self, in_features, layer_sizes, dropout_rate):
        super(FCNNs, self).__init__()
        self.fc_layers = self._make_fc_layers(in_features, layer_sizes, dropout_rate)

    def _make_fc_layers(self, in_features, layer_sizes, dropout_rate):
        layers = nn.ModuleList()
        for size in layer_sizes:
            layers.append(nn.Linear(in_features, size))
            layers.append(nn.PReLU())
            layers.append(nn.Dropout(dropout_rate))
            in_features = size
        layers.append(nn.Linear(in_features, 1))
        return layers

    def forward(self, x):
        for layer in self.fc_layers:
            x = layer(x)
        return x 