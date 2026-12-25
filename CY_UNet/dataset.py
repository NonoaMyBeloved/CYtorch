from torch.utils.data import Dataset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import(
    InterpolationMode,
    Resize,
    ToTensor,
    PILToTensor
)


class PetDataSet(Dataset):

    def __init__(self, root="./data", split="trainval", size=256, download=False):
        if size <= 0 or size % 16 != 0:
            raise ValueError("size must be a positive multiple of 16")

        self.dataset = OxfordIIITPet(
            root=root,
            split=split,
            target_types="segmentation",
            download=download
        )

        self.resize_image = Resize(
            (size, size),
            InterpolationMode.BILINEAR
        )

        self.resize_mask = Resize(
            (size, size),
            InterpolationMode.NEAREST
        )

        self.to_tensor = ToTensor()
        self.mask_to_tensor = PILToTensor()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, mask = self.dataset[index]

        image = self.to_tensor(self.resize_image(image))

        mask = self.mask_to_tensor(self.resize_mask(mask))
        mask = mask.squeeze(0).long() - 1

        return image, mask