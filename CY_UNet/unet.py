import torch
import torch.nn as nn

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        for layer in self.layers:
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(
                    layer.weight,
                    nonlinearity="relu"
                )
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.layers(x)


class Down(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )

        self.conv = DoubleConv(
            2 * out_channels,
            out_channels,
        )

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([skip, x], dim=1)

        return self.conv(x)


class UNet(nn.Module):

    def __init__(self, in_channels=3, num_classes=3):
        super().__init__()

        # 1. Encoder
        self.enc1 = DoubleConv(in_channels, out_channels=64)
        self.enc2 = Down(in_channels=64, out_channels=128)
        self.enc3 = Down(in_channels=128, out_channels=256)
        self.enc4 = Down(in_channels=256, out_channels=512)

        # 2. Bottleneck
        self.bottleneck = Down(in_channels=512, out_channels=1024)

        # 3. Decoder
        self.dec1 = Up(in_channels=1024, out_channels=512)
        self.dec2 = Up(in_channels=512, out_channels=256)
        self.dec3 = Up(in_channels=256, out_channels=128)
        self.dec4 = Up(in_channels=128, out_channels=64)

        # 4. Output
        self.output = nn.Conv2d(
            64,
            num_classes,
            kernel_size=1
        )

    def forward(self, x):
        if x.ndim != 4 or x.size(2) % 16 or x.size(3) % 16:
            raise ValueError(
                "Expected [N, C, H, W] with H and W divisible by 16."
            )

        # 1. Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        # 2. Bottleneck
        b = self.bottleneck(e4)

        # 3. Decoder
        d1 = self.dec1(b, e4)
        d2 = self.dec2(d1, e3)
        d3 = self.dec3(d2, e2)
        d4 = self.dec4(d3, e1)

        # 4. Output
        return self.output(d4)
