"""Training-only augmentation on unnormalized CHW float pixels."""

from torch.utils.data import Dataset
from torchvision import transforms


class AugmentedDataset(Dataset):
    """Wrap a training split without changing the underlying dataset or pixels."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset
        self.transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
        ])

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return self.transform(image), label
