import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from fcn32s import FCN32s

# 1. Select Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device: ", device)

# 2. Initialize model
model = FCN32s(
    num_classes=21,
    pretrained=False
)

# 3. Load pretrained segmentation weights
weights = torch.load(
    "fcn32s_from_caffe.pth",
    map_location="cpu",
    weights_only=True
)

state_dict = model.state_dict()

# 4. Match VGG16 convolution layer names
conv_layers = {
    "conv1_1": 0,
    "conv1_2": 2,

    "conv2_1": 5,
    "conv2_2": 7,

    "conv3_1": 10,
    "conv3_2": 12,
    "conv3_3": 14,

    "conv4_1": 17,
    "conv4_2": 19,
    "conv4_3": 21,

    "conv5_1": 24,
    "conv5_2": 26,
    "conv5_3": 28
}

for name, index in conv_layers.items():
    state_dict[f"features.{index}.weight"] = (
        weights[f"{name}.weight"]
    )

    state_dict[f"features.{index}.bias"] = (
        weights[f"{name}.bias"]
    )

# 5. Load converted FC layers and classifier
for name in ["fc6", "fc7", "score_fr"]:
    state_dict[f"{name}.weight"] = weights[f"{name}.weight"]
    state_dict[f"{name}.bias"] = weights[f"{name}.bias"]

# 6. Convert upsampling weights
indices = torch.arange(21)

state_dict["upscore.weight"] = (
    weights["upscore.weight"][indices, indices]
    .unsqueeze(1)
)

# 7. Apply weights
model.load_state_dict(state_dict)

model = model.to(device)
model.eval()

del weights, state_dict

# 8. Load image
image = Image.open("sample_cat.jpg").convert("RGB")
image.thumbnail((536, 714))
image_array = np.array(image, dtype=np.float32)

# 9. Processing: RGB -> BGR
x = image_array[:, :, ::-1].copy()
mean = np.array(
    [104.00699, 116.66877, 122.67892],
    dtype=np.float32
)

x -= mean

x = x.transpose(2, 0, 1)

x = torch.from_numpy(x)
x = x.unsqueeze(0).to(device)

# 10. Inference
with torch.inference_mode():
    output = model(x)
    mask = output.argmax(dim=1)

mask = mask.squeeze(0).cpu().numpy()

print("Input: ", x.shape)
print("Output: ", output.shape)
print("Mask: ", mask.shape)

# 11. Generate color mask
rng = np.random.default_rng(42)

palette = rng.integers(
    0, 256, size=(21, 3),
    dtype=np.uint8
)

palette[0] = [0, 0, 0]
color_mask = palette[mask]

# 12. Overlay segmentation mask
overlay = image_array.copy()

foreground = mask != 0

overlay[foreground] = (
    image_array[foreground] * 0.5 + color_mask[foreground] * 0.5
)

overlay = overlay.astype(np.uint8)

# 13. Visualize results
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(color_mask)
plt.title("FCN-32s Prediction")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title("Segmentation Overlay")
plt.axis("off")

plt.tight_layout()
plt.savefig("result.png", dpi=150)
plt.show()