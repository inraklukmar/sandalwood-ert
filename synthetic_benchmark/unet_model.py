import torch
import torch.nn as nn


class SmallUNet(nn.Module):
    """Input: (B,1,32,32) pseudosection image.
    Output: (B,1,64,64) dense log-resistivity field (one extra upsample stage
    beyond the input resolution, matching the canonical ground-truth grid)."""

    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
        self.pool1 = nn.MaxPool2d(2)  # 32->16
        self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
        self.pool2 = nn.MaxPool2d(2)  # 16->8
        self.bottleneck = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                                         nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)  # 8->16
        self.dec1 = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU())
        self.up2 = nn.ConvTranspose2d(32, 16, 2, stride=2)  # 16->32
        self.dec2 = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU())
        self.up3 = nn.ConvTranspose2d(16, 8, 2, stride=2)  # 32->64 (beyond input res)
        self.dec3 = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU())
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        s1 = self.enc1(x)          # 32x32,16
        p1 = self.pool1(s1)        # 16x16,16
        s2 = self.enc2(p1)         # 16x16,32
        p2 = self.pool2(s2)        # 8x8,32
        b = self.bottleneck(p2)    # 8x8,64

        u1 = self.up1(b)                       # 16x16,32
        d1 = self.dec1(torch.cat([u1, s2], 1))  # 16x16,32
        u2 = self.up2(d1)                       # 32x32,16
        d2 = self.dec2(torch.cat([u2, s1], 1))  # 32x32,16
        u3 = self.up3(d2)                       # 64x64,8
        d3 = self.dec3(u3)                      # 64x64,8
        out = self.head(d3)                     # 64x64,1
        return out

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    m = SmallUNet()
    x = torch.randn(2, 1, 32, 32)
    y = m(x)
    print("output shape:", y.shape, "params:", m.count_params())
