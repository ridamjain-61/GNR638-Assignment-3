import os
import glob
import torch
import torch.utils.data as data
from PIL import Image
import numpy as np

class LowLightDataset(data.Dataset):
    def __init__(self, images_path, size=256):
        super().__init__()
        self.data_list = glob.glob(os.path.join(images_path, "*.jpg"))
        self.size = size
        print("Total training examples:", len(self.data_list))

    def __getitem__(self, index):
        image_path = self.data_list[index]
        image = Image.open(image_path).convert('RGB')
        
        image = image.resize((self.size, self.size), Image.LANCZOS)
        
        # Normalize and convert to tensor
        image_np = (np.asarray(image) / 255.0).astype(np.float32)
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1)
        
        return image_tensor

    def __len__(self):
        return len(self.data_list)
