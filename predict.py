import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from unet import UNet

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using Device:", device)

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

model = UNet().to(device)

model.load_state_dict(
    torch.load(
        "/Users/vrohitha/Desktop/neuronnetworks/CNN/project-5_unet/UNet_CrackSegmentation.pth",
        map_location=device
    )
)

model.eval()

print("Model Loaded Successfully!")

image_path = "/Users/vrohitha/Desktop/neuronnetworks/CNN/project-5_unet/dataset/test/images/CFD_001.jpg"

image = Image.open(image_path).convert("RGB")

original_image = image.copy()

image = transform(image)

image = image.unsqueeze(0)

image = image.to(device)

with torch.no_grad():

    prediction = model(image)

    prediction = torch.sigmoid(prediction)

    prediction = (prediction > 0.5).float()

predicted_mask = prediction.squeeze().cpu().numpy()

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(original_image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(predicted_mask, cmap="gray")
plt.title("Predicted Mask")
plt.axis("off")

plt.show()    