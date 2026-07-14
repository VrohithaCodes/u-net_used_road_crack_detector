import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import CrackDataset
from unet import UNet

# =====================================
# Device
# =====================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using Device:", device)

# =====================================
# Transforms
# =====================================

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

mask_transform = transforms.Compose([
    transforms.Resize(
        (224, 224),
        interpolation=transforms.InterpolationMode.NEAREST
    ),
    transforms.ToTensor()
])

# =====================================
# Dataset
# =====================================

train_dataset = CrackDataset(
    image_dir="/Users/vrohitha/Desktop/neuronnetworks/CNN/project-5_unet/dataset/train/images",
    mask_dir="/Users/vrohitha/Desktop/neuronnetworks/CNN/project-5_unet/dataset/train/masks",
    transform=(image_transform, mask_transform)
)

test_dataset = CrackDataset(
    image_dir="/Users/vrohitha/Desktop/neuronnetworks/CNN/project-5_unet/dataset/test/images",
    mask_dir="/Users/vrohitha/Desktop/neuronnetworks/CNN/project-5_unet/dataset/test/masks",
    transform=(image_transform, mask_transform)
)

# =====================================
# DataLoader
# =====================================

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False
)

print("Training Images :", len(train_dataset))
print("Testing Images  :", len(test_dataset))

images, masks = next(iter(train_loader))

print("Image Batch :", images.shape)
print("Mask Batch  :", masks.shape)

# =====================================
# Visualize Dataset (Only Once)
# =====================================

image, mask = train_dataset[0]

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(image.permute(1,2,0))
plt.title("Input Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(mask.squeeze(), cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.show()

# =====================================
# Model
# =====================================

model = UNet().to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)

# =====================================
# Training
# =====================================

epochs = 1

best_loss = float("inf")

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for batch_idx, (images, masks) in enumerate(train_loader):

        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        loss = criterion(outputs, masks)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        if (batch_idx + 1) % 200 == 0:
            print(
                f"Epoch {epoch+1} | "
                f"Batch {batch_idx+1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    epoch_loss = running_loss / len(train_loader)

    print(f"Epoch [{epoch+1}/{epochs}] Loss : {epoch_loss:.4f}")

    if epoch_loss < best_loss:

        best_loss = epoch_loss

        torch.save(
            model.state_dict(),
            "UNet_CrackSegmentation.pth"
        )

        print("Best Model Saved!")