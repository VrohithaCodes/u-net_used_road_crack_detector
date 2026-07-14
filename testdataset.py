from dataset import CrackDataset

from torchvision import transforms

image_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

mask_transform = transforms.Compose([
    transforms.Resize((224,224), interpolation=transforms.InterpolationMode.NEAREST),
    transforms.ToTensor()
])

train_dataset = CrackDataset(
    image_dir="/Users/vrohitha/Desktop/neuronnetworks/CNN/project-5_unet/dataset/train/images",
    mask_dir="/Users/vrohitha/Desktop/neuronnetworks/CNN/project-5_unet/dataset/train/masks",
    transform=(image_transform, mask_transform)
)

print("Training Images:", len(train_dataset))

image, mask = train_dataset[0]

print(image.shape)
print(mask.shape)