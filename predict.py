import os
import cv2
import torch
import numpy as np

from model import UNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNet()

# 1. تحميل الأوزان الأصلية في متغير مؤقت أولاً
state_dict = torch.load("unet_dental_segmentation.pth", map_location=device)

# 2. تعديل المفاتيح ديناميكياً ليتوافق ملف كاجل (out) مع كود الموديل الحالي (final)
if "out.weight" in state_dict:
    state_dict["final.weight"] = state_dict.pop("out.weight")
if "out.bias" in state_dict:
    state_dict["final.bias"] = state_dict.pop("out.bias")

# 3. شحن الأوزان المعدلة داخل النموذج بأمان
model.load_state_dict(state_dict)

model.to(device)
model.eval()

def predict_image(image_path, save_path):
    # Read image as grayscale
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Resize to model input size
    image = cv2.resize(image, (256, 256))

    # Normalize
    image = image / 255.0

    # Convert to tensor
    image = torch.tensor(image, dtype=torch.float32)
    image = image.unsqueeze(0).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        output = model(image)
        output = torch.sigmoid(output)
        output = (output > 0.5).float()

    # Convert to image
    mask = output.squeeze().cpu().numpy()
    mask = (mask * 255).astype(np.uint8)

    # Save mask
    cv2.imwrite(save_path, mask)

    return save_path