import torch
import torch.nn as nn


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True)

        )

    def forward(self, x):

        return self.conv(x)

class Encoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = DoubleConv(3, 64)

        self.conv2 = DoubleConv(64, 128)

        self.conv3 = DoubleConv(128, 256)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    def forward(self, x):
        skip1 = self.conv1(x)

        x = self.pool(skip1)

        skip2 = self.conv2(x)

        x = self.pool(skip2)

        skip3 = self.conv3(x)

        x = self.pool(skip3)

        return x, skip1, skip2, skip3   
class Bottleneck(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv = DoubleConv(256, 512)

    def forward(self, x):

        return self.conv(x)    
class Decoder(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )

        self.conv = DoubleConv(
            out_channels * 2,
            out_channels
        )

    def forward(self, x, skip):

        x = self.up(x)

        x = torch.cat([x, skip], dim=1)

        x = self.conv(x)

        return x
class UNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = Encoder()

        self.bottleneck = Bottleneck()

        self.decoder1 = Decoder(512, 256)

        self.decoder2 = Decoder(256, 128)

        self.decoder3 = Decoder(128, 64)

        self.final = nn.Conv2d(
            64,
            1,
            kernel_size=1
        )

    def forward(self, x):

        x, skip1, skip2, skip3 = self.encoder(x)

        x = self.bottleneck(x)

        x = self.decoder1(x, skip3)

        x = self.decoder2(x, skip2)

        x = self.decoder3(x, skip1)

        x = self.final(x)

        return x
if __name__ == "__main__":

    x = torch.randn(1, 3, 224, 224)

    model = UNet()

    output = model(x)

    print("Input Shape :", x.shape)

    print("Output Shape:", output.shape)