import torch
import torch.nn as nn


class SEBlock(nn.Module):
    def __init__(self, channel, reduction=4):
        super().__init__()
        reduced_channel = max(channel // reduction, 2)
        self.fc = nn.Sequential(
            nn.Linear(channel, reduced_channel, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channel, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = x.pow(2).mean(dim=2).sqrt().view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)


class MultiScaleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        branch = [out_channels // 4] * 4
        branch[-1] += out_channels - sum(branch)
        if min(branch) <= 0:
            raise ValueError(f"out_channels must be >= 4 (got {out_channels})")

        self.b1 = nn.Conv1d(in_channels, branch[0], kernel_size=3, padding=1)
        self.b2 = nn.Conv1d(in_channels, branch[1], kernel_size=5, padding=2)
        self.b3 = nn.Conv1d(in_channels, branch[2], kernel_size=11, padding=5)
        self.b4 = nn.Conv1d(in_channels, branch[3], kernel_size=1)

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)


class LockedDropout(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x):
        if (not self.training) or self.p <= 0.0:
            return x
        if self.p >= 1.0:
            return torch.zeros_like(x)
        mask = x.new_empty((x.size(0), 1, x.size(2))).bernoulli_(1.0 - self.p)
        mask = mask / (1.0 - self.p)
        return x * mask


class SkiCLSTM(nn.Module):
    """Notebook-equivalent BiLSTM model.

    The notebook names this class `BiLSTM`, but it is a calibrated CNN + unidirectional
    residual LSTM. Defaults are kept identical to the notebook.
    """

    def __init__(
        self,
        input_size,
        hidden_size=128,
        num_layers=2,
        dropout=0.35,
        num_classes=2,
        feature_dim=64,
    ):
        super().__init__()
        self.calibration = nn.Conv1d(input_size, input_size, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(input_size)

        self.feature_dim = int(feature_dim)
        self.feature_extractor = nn.Sequential(
            MultiScaleConv(input_size, self.feature_dim),
            SEBlock(self.feature_dim, reduction=4),
            nn.ReLU(),
        )

        self.layers = nn.ModuleList()
        self.rnn_out_dim = hidden_size

        self.layers.append(
            nn.LSTM(self.feature_dim, hidden_size, bidirectional=False, batch_first=True)
        )
        for _ in range(num_layers - 1):
            self.layers.append(
                nn.LSTM(hidden_size, hidden_size, bidirectional=False, batch_first=True)
            )

        self.recurrent_dropout = LockedDropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(self.rnn_out_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x, return_sequence: bool = False):
        x = x.permute(0, 2, 1)

        x = self.calibration(x)
        x = self.bn(x)
        x = self.feature_extractor(x)

        x = x.permute(0, 2, 1)
        x = self.recurrent_dropout(x)

        out, _ = self.layers[0](x)
        out = self.recurrent_dropout(out)

        for i in range(1, len(self.layers)):
            residual = out
            out = self.recurrent_dropout(out)
            out, _ = self.layers[i](out)
            out = out + residual
            out = self.recurrent_dropout(out)

        logits_seq = self.classifier(out)

        if return_sequence or self.training:
            return logits_seq

        return logits_seq[:, -1, :]
