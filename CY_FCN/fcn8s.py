import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights


class FCN8s(nn.Module):

    def __init__(self, num_classes=21, pretrained=True):
        super().__init__()

        weights = VGG16_Weights.DEFAULT if pretrained else None
        vgg = vgg16(weights=weights)

        # VGG16 Feature Extractor
        self.features = vgg.features
        self.features[0].padding = (100, 100)

        for layer in self.features:
            if isinstance(layer, nn.MaxPool2d):
                layer.ceil_mode = True

        # Fully Connected -> Convolution
        self.fc6 = nn.Conv2d(512, 4096, kernel_size=7)
        self.relu6 = nn.ReLU(inplace=True)
        self.drop6 = nn.Dropout(p=0.5)

        self.fc7 = nn.Conv2d(4096, 4096, kernel_size=1)
        self.relu7 = nn.ReLU(inplace=True)
        self.drop7 = nn.Dropout(p=0.5)

        # Class Prediction (stride 32)
        self.score_fr = nn.Conv2d(4096, num_classes, kernel_size=1)

        # Pool4 Class Prediction (stride 16)
        self.score_pool4 = nn.Conv2d(512, num_classes, kernel_size=1)

        # Pool3 Class Prediction
        self.score_pool3 = nn.Conv2d(256, num_classes, kernel_size=1)

        # 2x Upsampling
        self.upscore2 = nn.ConvTranspose2d(
            num_classes,
            num_classes,
            kernel_size=4,
            stride=2,
            groups=num_classes,
            bias=False
            )

        # 2x Upsampling (stride 16 -> 8)
        self.upscore_pool4 = nn.ConvTranspose2d(
            num_classes,
            num_classes,
            kernel_size=4,
            stride=2,
            groups=num_classes,
            bias=False
        )

        # 8x Upsampling (stride 8 -> 1)
        self.upscore8 = nn.ConvTranspose2d(
            num_classes,
            num_classes,
            kernel_size=16,
            stride=8,
            groups=num_classes,
            bias=False
        )
        

        self._init_weights(vgg)

    def _init_weights(self, vgg):

        with torch.no_grad():

            # Convert FC6 weights
            self.fc6.weight.copy_(
                vgg.classifier[0].weight.reshape(
                    4096, 512, 7, 7
                )
            )
            self.fc6.bias.copy_(
                vgg.classifier[0].bias
            )

            # Convert FC7 weights
            self.fc7.weight.copy_(
                vgg.classifier[3].weight.reshape(
                    4096, 4096, 1, 1
                )
            )
            self.fc7.bias.copy_(
                vgg.classifier[3].bias
            )

            # Initialize class prediction layers
            nn.init.zeros_(self.score_fr.weight)
            nn.init.zeros_(self.score_fr.bias)

            nn.init.zeros_(self.score_pool4.weight)
            nn.init.zeros_(self.score_pool4.bias)

            nn.init.zeros_(self.score_pool3.weight)
            nn.init.zeros_(self.score_pool3.bias)

            # Initialize 2x upsampling weights
            kernel2 = self._bilinear_kernel(4)

            self.upscore2.weight.copy_(
                kernel2.reshape(1, 1, 4, 4)
                .expand_as(self.upscore2.weight)
            )

            self.upscore_pool4.weight.copy_(
                kernel2.reshape(1, 1, 4, 4)
                .expand_as(self.upscore_pool4.weight)
            )

            # Initialize 8x upsampling weights
            kernel8 = self._bilinear_kernel(16)

            self.upscore8.weight.copy_(
                kernel8.reshape(1, 1, 16, 16)
                .expand_as(self.upscore8.weight)
            )

        # Freeze upsampling weights
        self.upscore2.weight.requires_grad_(False)
        self.upscore_pool4.weight.requires_grad_(False)
        self.upscore8.weight.requires_grad_(False)


    @staticmethod
    def _bilinear_kernel(size):

        factor = (size + 1) // 2

        center = (
            factor - 1 if size % 2 == 1
            else factor - 0.5
        )

        grid = torch.arange(size, dtype=torch.float32)

        filt = 1 - torch.abs(grid - center) / factor

        return filt[:, None] * filt[None, :]


    def forward(self, x):

        h, w = x.shape[-2:]

        # VGG16: Input -> Pool3
        pool3 = self.features[:17](x)

        # VGG16: Pool3 -> Pool4
        pool4 = self.features[17:24](pool3)

        # VGG16: Pool4 -> Pool5
        x = self.features[24:](pool4)

        # FC6
        x = self.fc6(x)
        x = self.relu6(x)
        x = self.drop6(x)

        # FC7
        x = self.fc7(x)
        x = self.relu7(x)
        x = self.drop7(x)

        # Stride 32 class prediction
        score = self.score_fr(x)

        # Upsampling: stride 32 -> stride 16
        score = self.upscore2(score)

        # Pool4 class prediction
        score_pool4 = self.score_pool4(pool4)

        # Crop for spatial alignment
        score_pool4 = score_pool4[
            :, :,
            5:5 + score.shape[2],
            5:5 + score.shape[3]
        ]

        # First Skip Connection (stride 16)
        fuse_pool4 = score + score_pool4

        # Upsampling: stride 16 -> stride 8
        score = self.upscore_pool4(fuse_pool4)

        # Pool3 class prediction
        score_pool3 = self.score_pool3(pool3)

        # Crop for spatial alignment
        score_pool3 = score_pool3[
            :, :,
            9:9 + score.shape[2],
            9:9 + score.shape[3]
        ]

        # Second Skip Connection (stride 8)
        fuse_pool3 = score + score_pool3

        # 8x Upsampling
        x = self.upscore8(fuse_pool3)

        # Crop to original image size
        x = x[:, :, 31:31 + h, 31:31 + w]

        return x