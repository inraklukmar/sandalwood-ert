"""
Skip-connection ablation: identical to SmallUNet (unet_model.py) except the
two decoder concatenations are removed, so the decoder only ever sees the
upsampled bottleneck/decoder features, never the corresponding encoder
feature map. Everything else (channel counts, kernel sizes, activations,
training procedure, loss) is held fixed so the comparison isolates the
effect of the skip connections alone.
"""
import torch
import torch.nn as nn


class SmallUNetNoSkip(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                                         nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())   # no concat -> 32 in, not 64
        self.up2 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())   # no concat -> 16 in, not 32
        self.up3 = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.dec3 = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU())
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        s1 = self.enc1(x)
        p1 = self.pool1(s1)
        s2 = self.enc2(p1)
        p2 = self.pool2(s2)
        b = self.bottleneck(p2)

        u1 = self.up1(b)
        d1 = self.dec1(u1)          # no skip
        u2 = self.up2(d1)
        d2 = self.dec2(u2)          # no skip
        u3 = self.up3(d2)
        d3 = self.dec3(u3)
        out = self.head(d3)
        return out

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    m = SmallUNetNoSkip()
    x = torch.randn(2, 1, 32, 32)
    y = m(x)
    print("output shape:", y.shape, "params:", m.count_params())
