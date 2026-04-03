import os
import glob
import time
import torch
import torchvision
import numpy as np
from PIL import Image
from model import DCENet

def test_model(model_path, test_data_dir, output_dir):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    net = DCENet().to(device)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.eval()

    test_images = glob.glob(os.path.join(test_data_dir, "*", "*.jpg"))
    if not test_images:
        # Fallback if there are no subfolders
        test_images = glob.glob(os.path.join(test_data_dir, "*.jpg"))

    os.makedirs(output_dir, exist_ok=True)

    with torch.no_grad():
        for image_path in test_images:
            img = Image.open(image_path).convert('RGB')
            img_tensor = (np.asarray(img)/255.0).astype(np.float32)
            img_tensor = torch.from_numpy(img_tensor).permute(2, 0, 1).unsqueeze(0).to(device)

            start = time.time()
            _, enhanced_image, _ = net(img_tensor)
            end_time = time.time() - start

            print(f"Processed {os.path.basename(image_path)} in {end_time:.4f}s")
            
            # Preserve folder structure if necessary or just save to output_dir
            sub_folder = os.path.basename(os.path.dirname(image_path))
            out_path = os.path.join(output_dir, sub_folder)
            os.makedirs(out_path, exist_ok=True)
            result_path = os.path.join(out_path, os.path.basename(image_path))

            torchvision.utils.save_image(enhanced_image, result_path)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default="snapshots/Epoch0.pth") # Change as needed
    parser.add_argument('--test_data', type=str, default="../data/test_data/")
    parser.add_argument('--output_dir', type=str, default="../data/result/My-DCE_tests/")
    args = parser.parse_args()
    
    test_model(args.model_path, args.test_data, args.output_dir)
