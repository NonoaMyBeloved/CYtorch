import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights

class FCN32s(nn.Module):
    def __init__(self, num_classes=21, pretrained=True):
        super().__init__()

        # 1. Load VGG16
        weights = VGG16_Weights.DEFAULT if pretrained else None
        vgg = vgg16(weights=weights)


        # 2. Feature extractor
        self.features = vgg.features
        self.features[0].padding = (100, 100)

        for layer in self.features:
            if isinstance(layer, nn.MaxPool2d):
                layer.ceil_mode = True

        # 3. Convert fc6 to convolution
        self.fc6 = nn.Conv2d(512, 4096, kernel_size=7)
        self.relu6 = nn.ReLU(inplace=True)
        self.drop6 = nn.Dropout(p=0.5)

        # 4. Conver fc7 to convolution
        self.fc7 = nn.Conv2d(4096, 4096, kernel_size=1)
        self.relu7 = nn.ReLU(inplace=True)
        self.drop7 = nn.Dropout(p=0.5)

        # 5. Pixel-wise classifier
        self.score_fr = nn.Conv2d(4096, num_classes, kernel_size=1)

        # 6. Upsampling
        self.upscore = nn.ConvTranspose2d(
            num_classes,
            num_classes,
            kernel_size=64,
            stride=32,
            groups=num_classes,
            bias=False
        )

        # 7. Initialize weights
        self._init_weights(vgg)

    def _init_weights(self, vgg):
        with torch.no_grad():

            # Convert pretrained FC weights
            self.fc6.weight.copy_(
                vgg.classifier[0].weight.reshape(4096, 512, 7, 7)
            )
            self.fc6.bias.copy_(
                vgg.classifier[0].bias
            )
            self.fc7.weight.copy_(
                vgg.classifier[3].weight.reshape(4096, 4096, 1, 1)
            )
            self.fc7.bias.copy_(
                vgg.classifier[3].bias
            )

            # Initialize new classifier
            nn.init.zeros_(self.score_fr.weight)
            nn.init.zeros_(self.score_fr.bias)

            # Initialize bilinear upsampling
            kernel = self._bilinear_kernel(64)

            self.upscore.weight.copy_(
                kernel.reshape(1, 1, 64, 64).expand_as(
                    self.upscore.weight
                )
            )

        # Freeze upsampling weights
        self.upscore.weight.requires_grad_(False)

    @staticmethod
    def _bilinear_kernel(size):
        factor = (size + 1) // 2 # If size is 64, factor is 32

        if size % 2 == 1:
            center = factor - 1
        else:
            center = factor - 0.5

        grid = torch.arange(size, dtype=torch.float32)
        filt = 1 - torch.abs(grid - center) / factor
        kernel = filt[:, None] * filt[None, :]

        return kernel

    def forward(self, x):
        h, w = x.shape[-2:]

        # Feature extraction
        x = self.features(x)

        # Convolutionalized FC layers
        x = self.fc6(x)
        x = self.relu6(x)
        x = self.drop6(x)

        x = self.fc7(x)
        x = self.relu7(x)
        x - self.drop7(x)

        # Coarse classification map
        x = self.score_fr(x)

        # Upsampling
        x = self.upscore(x)

        # Align output with input image
        x = x[:, :, 19:19+h, 19:19+w]

        return x

if __name__ == "__main__":
    model = FCN32s(num_classes=21, pretrained=False)
    model.eval()

    x = torch.randn(1, 3, 256, 256)
    with torch.inference_mode():
        output = model(x)
        prediction = output.argmax(dim=1)

    print("Input: ", x.shape)
    print("Output: ", output.shape)
    print("Prediction: ", prediction.shape)