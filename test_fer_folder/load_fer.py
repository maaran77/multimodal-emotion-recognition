from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

data_path = r"C:\Multimodal-emotion-recognition\Data\FER2013_image_dataset\train"

dataset = datasets.ImageFolder(data_path, transform=transform)

print(dataset.classes)
print(len(dataset))
# Image preprocessing
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor()
])

# Load training dataset
train_dataset = datasets.ImageFolder(
    r"C:\Multimodal-emotion-recognition\Data\FER2013_image_dataset\train",
    transform=transform
)

# Create batches
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

print("Emotion Classes:")
print(train_dataset.classes)

print("\nTotal Training Images:")
print(len(train_dataset))