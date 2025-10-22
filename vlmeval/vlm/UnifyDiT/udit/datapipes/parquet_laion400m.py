import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import T5Tokenizer, T5ForConditionalGeneration
from glob import glob



class ImageCaptionDataset(Dataset):
    def __init__(self, parquet_dir, image_folder, image_size=(256, 256), t5_model_name="t5-small"):
        """
        Initializes the ImageCaptionDataset by reading all parquet files from a directory.

        Args:
            parquet_dir (str): Path to the directory containing parquet files.
            image_folder (str): Path to the folder containing images.
            image_size (tuple, optional): Desired size for resizing images (width, height). Defaults to (256, 256).
            t5_model_name (str, optional): Name of the T5 model for embedding captions. Defaults to "t5-small".
        """
        # 1. Read all parquet files from the specified directory
        parquet_files = glob(os.path.join(parquet_dir, "**/*.parquet"), recursive=True)
        
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found in the directory: {parquet_dir}")

        all_data = []
        for file in parquet_files:
            try:
                df = pd.read_parquet(file)
                all_data.append(df)
            except Exception as e:
                print(f"Warning: Could not read parquet file {file}. Skipping. Error: {e}")
        
        # Concatenate all dataframes into a single one
        self.parquet_data = pd.concat(all_data, ignore_index=True)
        
        self.image_folder = image_folder

        self.image_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        self.tokenizer = T5Tokenizer.from_pretrained(t5_model_name, local_files_only=True)
        self.t5_model = T5ForConditionalGeneration.from_pretrained(t5_model_name, local_files_only=True)
        
    def __len__(self):
        return len(self.parquet_data['key'])

    def get_image_path(self, key: str) -> str:
        if not isinstance(key, str) or len(key) != 9 or not key.isdigit():
            raise ValueError("Key必须是9位数字组成的字符串。")

        folder_name = key[:5]
        image_file_name = key + ".jpg" # 这里假设图片是.jpg格式，如果不是请修改

        possible_parts = ["part_1", "part_2", "part_3", "part_5"]
        for part in possible_parts:
            # 尝试构建路径：/pfs/mt-leJ4Vb/datasets/laion400m/part_X/folder_name/image_file_name
            potential_path = os.path.join(self.image_folder, part, folder_name, image_file_name)
            if os.path.exists(potential_path):
                return potential_path
        
        # 如果遍历所有part_X都没有找到，则返回None或者抛出错误
        return None # 或者可以抛出 FileN

    def __getitem__(self, idx):
        while True:
            key, caption = self.parquet_data['key'][idx], self.parquet_data['caption'][idx]
            
            image_path = self.get_image_path(key)
            if image_path is None:
                idx += 1
                continue

            try:
                # 1. Load and transform image
                image = Image.open(image_path).convert("RGB")
                image = self.image_transform(image)

                inputs = self.tokenizer(caption, return_tensors="pt", padding="max_length", truncation=True, max_length=256)
                
                with torch.no_grad():
                    t5_embedding = self.t5_model.encoder(**inputs).last_hidden_state.mean(dim=1).squeeze()

                return image, t5_embedding
            except Exception as e:
                idx += 1
        

if __name__ == "__main__":
    dataset = ImageCaptionDataset(
        parquet_dir='/pfs/mt-leJ4Vb/datasets/laion400m/meta/laion400m/laion400', 
        image_folder='/pfs/mt-leJ4Vb/datasets/laion400m/'
    )
    for data in dataset:
        print(data[0].shape, data[1].shape)
        