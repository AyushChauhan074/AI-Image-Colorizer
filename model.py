import torch
import torch.nn as nn
from torchvision import models


class UNetGenerator(nn.Module):
    """
    U-Net Generator with ResNet-18 encoder for image colorization.
    
    Input:  (N, 1, H, W)   — L channel (lightness), normalized to [-1, 1]
    Output: (N, 2, H, W)   — ab channels, in [-1, 1] (Tanh activation)
    
    The encoder replaces ResNet's first conv layer with a 1-channel input conv
    and initializes it by averaging the pretrained 3-channel weights.
    """

    def __init__(self, input_c=1, output_c=2):
        super(UNetGenerator, self).__init__()

        # Load Pretrained ResNet-18
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Replace first conv: 3-channel → 1-channel input
        # Initialize by averaging the pretrained RGB weights across the channel dim
        original_conv1 = resnet.conv1
        self.input_conv = nn.Conv2d(
            input_c, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        with torch.no_grad():
            self.input_conv.weight.copy_(original_conv1.weight.mean(dim=1, keepdim=True))

        # Encoder (ResNet backbone)
        self.enc0 = nn.Sequential(
            self.input_conv, resnet.bn1, resnet.relu, resnet.maxpool
        )  # -> (64, H/4, W/4)  e.g. (64, 64, 64) for 256×256 input
        self.enc1 = resnet.layer1  # -> (64,  64, 64)
        self.enc2 = resnet.layer2  # -> (128, 32, 32)
        self.enc3 = resnet.layer3  # -> (256, 16, 16)
        self.enc4 = resnet.layer4  # -> (512,  8,  8)

        # Decoder with skip connections
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = self._conv_block(256 + 256, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = self._conv_block(128 + 128, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = self._conv_block(64 + 64, 64)

        # Two more upsamples to go from 64×64 → 128×128 → 256×256
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)   # -> (32, 128, 128)
        self.up0 = nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2)   # -> (32, 256, 256)

        self.final_conv = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(32, output_c, 1),
            nn.Tanh(),
        )

    @staticmethod
    def _conv_block(in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        """
        Args:
            x: (N, 1, H, W) — L channel input
        Returns:
            (N, 2, H, W) — predicted ab channels
        """
        # Encoder
        e0 = self.enc0(x)   # (64,  64,  64)
        e1 = self.enc1(e0)  # (64,  64,  64)
        e2 = self.enc2(e1)  # (128, 32,  32)
        e3 = self.enc3(e2)  # (256, 16,  16)
        e4 = self.enc4(e3)  # (512,  8,   8)

        # Decoder with skip connections
        d4 = self.dec4(torch.cat([self.up4(e4), e3], dim=1))  # (256, 16, 16)
        d3 = self.dec3(torch.cat([self.up3(d4), e2], dim=1))  # (128, 32, 32)
        d2 = self.dec2(torch.cat([self.up2(d3), e1], dim=1))  # (64,  64, 64)

        # Upsample to full resolution (no skip connections for these)
        d1 = self.up1(d2)          # (32, 128, 128)
        d0 = self.up0(d1)          # (32, 256, 256)

        return self.final_conv(d0)  # (2, 256, 256)


class PatchDiscriminator(nn.Module):
    """
    PatchGAN Discriminator (70×70 receptive field).

    Input:  (N, input_c, H, W) — concatenation of L channel (1) + ab channels (2) = 3 channels
    Output: (N, 1, H', W')     — patch-level real/fake predictions
    """

    def __init__(self, input_c=3, num_filters=64, n_down=3):
        super(PatchDiscriminator, self).__init__()
        model = [self._get_layers(input_c, num_filters, norm=False)]
        model += [
            self._get_layers(
                num_filters * 2 ** i,
                num_filters * 2 ** (i + 1),
                s=1 if i == (n_down - 1) else 2,
            )
            for i in range(n_down)
        ]
        model += [self._get_layers(num_filters * 2 ** n_down, 1, s=1, norm=False, act=False)]
        self.model = nn.Sequential(*model)

    @staticmethod
    def _get_layers(ni, nf, k=4, s=2, p=1, norm=True, act=True):
        layers = [nn.Conv2d(ni, nf, k, s, p, bias=not norm)]
        if norm:
            layers += [nn.BatchNorm2d(nf)]
        if act:
            layers += [nn.LeakyReLU(0.2, True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    # Quick sanity check
    input_tensor = torch.randn(1, 1, 256, 256)
    netG = UNetGenerator()
    outG = netG(input_tensor)
    print(f"Generator Input: {input_tensor.shape}")
    print(f"Generator Output: {outG.shape}")
