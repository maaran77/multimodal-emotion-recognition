from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
from torchvision import datasets

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TRAIN_DIR = os.path.join(BASE_DIR, "Data", "FER2013_image_dataset", "train")

train_dataset = datasets.ImageFolder(TRAIN_DIR)

print("Classes:", train_dataset.classes)
print("Total images:", len(train_dataset))
# Transform
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor()
])

# Dataset
train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=transform
)

# DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=9,
    shuffle=True
)

# Get one batch
images, labels = next(iter(train_loader))

# Plot images
fig, axes = plt.subplots(3, 3, figsize=(6, 6))

for i, ax in enumerate(axes.flat):
    ax.imshow(images[i].squeeze(), cmap='gray')
    ax.set_title(train_dataset.classes[labels[i]])
    ax.axis('off')

plt.tight_layout()
plt.show()