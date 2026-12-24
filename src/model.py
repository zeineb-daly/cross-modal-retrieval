"""Baseline: a small CNN and a small GRU trained from scratch."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=2, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(y)) + self.skip(x))


class ImageEncoder(nn.Module):
    def __init__(self, embed_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            ResidualBlock(32, 64), ResidualBlock(64, 128), ResidualBlock(128, 256), ResidualBlock(256, 256),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, embed_dim))

    def forward(self, x):
        return F.normalize(self.head(self.net(x).mean(dim=(2, 3))), dim=-1)


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, word_dim, embed_dim, dropout):
        super().__init__()
        self.words = nn.Embedding(vocab_size, word_dim, padding_idx=0)
        self.gru = nn.GRU(word_dim, embed_dim // 2, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(embed_dim, embed_dim)

    def forward(self, ids):
        lengths = (ids != 0).sum(dim=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.drop(self.words(ids)), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return F.normalize(self.head(self.drop(torch.cat([h[0], h[1]], dim=-1))), dim=-1)


class DualEncoder(nn.Module):
    """Images and captions are mapped to the same space, as in CLIP."""

    def __init__(self, vocab_size, embed_dim=256, word_dim=256, dropout=0.3):
        super().__init__()
        self.image = ImageEncoder(embed_dim, dropout)
        self.text = TextEncoder(vocab_size, word_dim, embed_dim, dropout)
        self.log_scale = nn.Parameter(torch.tensor(1 / 0.07).log())

    def forward(self, images, ids):
        scale = self.log_scale.clamp(max=4.6052).exp()  # at most 100
        return scale * self.image(images) @ self.text(ids).T


def contrastive_loss(logits):
    """Symmetric cross-entropy: the correct pairs are on the diagonal."""
    target = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
