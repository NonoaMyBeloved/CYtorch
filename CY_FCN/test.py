import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2

from PIL import Image
from pathlib import Path
from fcn32s import FCN32s
from fcn16s import FCN16s
from fcn8s import FCN8s

# Model and image settings
MODEL_NAME = "fcn8s"
IMAGE_PATH = "./imgs/two_cats.jpg"

# PASCAL VOC class names
CLASSES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor"
]

# Draw class names on segmentation results
def draw_labels(image, mask):

    result = image.copy()

    class_ids = np.unique(mask)

    for class_id in class_ids:

        # Ignore background
        if class_id == 0:
            continue

        # Extract binary mask
        region = (mask == class_id).astype(np.uint8)

        # Find connected components
        num_labels, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                region,
                connectivity=8
            )
        )

        # Iterate through individual components
        for i in range(1, num_labels):

            # Get component area
            area = stats[i, cv2.CC_STAT_AREA]

            # Ignore small components
            if area / mask.size < 0.005:
                continue

            # Get center coordinates
            center_x, center_y = centroids[i]

            center_x = int(center_x)
            center_y = int(center_y)

            # Check whether the center is inside the component
            if labels[center_y, center_x] != i:
                ys, xs = np.where(labels == i)

                distances = (
                    (xs - center_x)**2 +
                    (ys - center_y)**2
                )

                index = np.argmin(distances)

                center_x = int(xs[index])
                center_y = int(ys[index])

            # Get class name
            text = CLASSES[class_id]

            # Font settings
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            thickness = 2

            # Calculate text size
            (text_w, text_h), baseline = cv2.getTextSize(
                text, font, font_scale, thickness
            )

            # Align text center
            x = center_x - text_w // 2
            y = center_y + text_h // 2

            # Adjust text position
            h, w = result.shape[:2]

            x = max(0, min(x, w - text_w - 1))
            y = max(text_h, min(y, h - baseline - 1))

            # Draw black outline
            cv2.putText(
                result,
                text,
                (x, y),
                font,
                font_scale,
                (0, 0, 0),
                thickness + 2,
                cv2.LINE_AA
            )

            # Draw white text
            cv2.putText(
                result,
                text,
                (x, y),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA
            )

    return result

# 1. Select Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device: ", device)


# 2. Initialize Model
if MODEL_NAME == "fcn32s":

    model = FCN32s(
        num_classes=21,
        pretrained=False
    )

    score_layers = [
        "fc6", "fc7", "score_fr"
    ]

    upscore_layers = [
        "upscore"
    ]

elif MODEL_NAME == "fcn16s":

    model = FCN16s(
        num_classes=21,
        pretrained=False
    )

    score_layers = [
        "fc6", "fc7", "score_fr",
        "score_pool4"
    ]

    upscore_layers = [
        "upscore2", "upscore16"
    ]

elif MODEL_NAME == "fcn8s":

    model = FCN8s(
        num_classes=21,
        pretrained=False
    )

    score_layers = [
        "fc6", "fc7", "score_fr",
        "score_pool4", "score_pool3"
    ]

    upscore_layers = [
        "upscore2", "upscore_pool4", "upscore8"
    ]

else:
    raise ValueError("Invalid model name")


print("Model: ", model)


# 3. Load pretrained segmentation weights
weights = torch.load(
    f"{MODEL_NAME}_from_caffe.pth",
    map_location="cpu",
    weights_only=True
)

state_dict = {}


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


# 5. Load converted FC layers and classifiers
for name in score_layers:

    state_dict[f"{name}.weight"] = (
        weights[f"{name}.weight"]
    )

    state_dict[f"{name}.bias"] = (
        weights[f"{name}.bias"]
    )


# 6. Convert upsampling weights
indices = torch.arange(21)

for name in upscore_layers:

    state_dict[f"{name}.weight"] = (
        weights[f"{name}.weight"][indices, indices]
        .unsqueeze(1)
    )


# 7. Apply weights
model.load_state_dict(state_dict)

model = model.to(device)
model.eval()

del weights, state_dict


# 8. Load image
image = Image.open(IMAGE_PATH).convert("RGB")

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


# Print detected classes
print("\nDetected Classes:")

for class_id in np.unique(mask):

    pixel_count = np.sum(mask == class_id)

    ratio = pixel_count / mask.size * 100

    print(
        f"{class_id:2d} | "
        f"{CLASSES[class_id]:12s} | "
        f"{pixel_count:7d} pixels | "
        f"{ratio:.2f}%"
    )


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
    image_array[foreground] * 0.5 
    + color_mask[foreground] * 0.5
)

overlay = overlay.astype(np.uint8)


# 13. Draw class names
labeled_mask = draw_labels(color_mask, mask)

labeled_overlay = draw_labels(overlay, mask)


# 14. Visualize results
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(labeled_mask)
plt.title(f"{MODEL_NAME.upper()} Prediction")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(labeled_overlay)
plt.title("Segmentation Overlay")
plt.axis("off")

plt.tight_layout()

result_dir = Path(__file__).resolve().parent / "results"
result_dir.mkdir(exist_ok=True)

plt.savefig(
    result_dir / f"{MODEL_NAME}_result.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()