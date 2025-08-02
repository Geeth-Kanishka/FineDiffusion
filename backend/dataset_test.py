"""dataset_test

code to create the conditional image dataset
Must be run on colab or kaggle 
commands are starting with '!' 

"""

# ! pip install datasets -q

from datasets import load_dataset

dataset = load_dataset("")

from IPython.display import display, Image
import requests
from io import BytesIO

samples = dataset['train'].shuffle().select(range(5))
i = 0

for sample in samples:
    print(f"Sample {i+1}:")
    image_url = sample['URL']
    response = requests.get(image_url)
    img_bytes = BytesIO(response.content).getvalue()
    display(Image(img_bytes))
    print(f"TEXT: {sample['TEXT']}")
    print(f"RES: {sample['WIDTH']} * {sample['HEIGHT']}")
    print()
    i += 1

# !pip install img2dataset -q

# !pip index versions albumentations

import pandas as pd
print(dataset)

df = pd.DataFrame(dataset['train'])
df_urls = df[['URL', 'TEXT']]
df_urls.to_csv("laion_aesthetics.csv", index=False)

import pandas as pd
df = pd.DataFrame(dataset['train'])
df_urls = df[['URL', 'TEXT']]
num_images_to_save = 50000
df_urls_limited = df_urls.sample(n=num_images_to_save, random_state=1)
df_urls_limited.to_csv("laion_aesthetics_limited.csv", index=False)

df2 = pd.read_csv('/content/laion_aesthetics.csv')
df2.to_parquet('output.parquet', index=False)

df2 = pd.read_csv('/content/laion_aesthetics_limited.csv')
df2.to_parquet('output.parquet', index=False)

# !rm -rf /content/mydataset

# !pip install albumentations==1.4.10

# !nproc

# !img2dataset \
#     --url_list "/content/output.parquet" \
#     --input_format "parquet" \
#     --url_col "URL" \
#     --caption_col "TEXT" \
#     --output_format "files" \
#     --output_folder "laion" \
#     --processes_count 8 \
#     --thread_count 24 \
#     --min_image_size 512 \
#     --image_size 512 \
#     --resize_mode "center_crop "

# !pip install Pillow opencv-python

import os
from PIL import Image
import cv2
import numpy as np

base_dir = '/content/laion'
mydataset_dir = '/content/mydataset'
images_dir = os.path.join(mydataset_dir, 'images')
conditioning_images_dir = os.path.join(mydataset_dir, 'conditioning_images')
os.makedirs(images_dir, exist_ok=True)
os.makedirs(conditioning_images_dir, exist_ok=True)

import os
import numpy as np
from PIL import Image
import cv2
import json

def process_images(base_dir, images_dir, conditioning_images_dir, output_file):
    i = 0
    subdirs = [x for x in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, x))]
    subdirs = sorted(subdirs, key=int)

    with open(output_file, 'w', encoding='utf-8') as out_file:
        for subdir in subdirs:
            subdir_path = os.path.join(base_dir, subdir)
            print("Processing subdir:", subdir_path)
            for file in os.listdir(subdir_path):
                if file.endswith('.jpg'):
                    file_path = os.path.join(subdir_path, file)
                    text_file = file_path.replace('.jpg', '.txt')
                    if os.path.exists(text_file):
                        with open(text_file, 'r', encoding='utf-8') as txt_file:
                            text = txt_file.read().strip()
                        with Image.open(file_path) as img:
                            img = img.convert('RGB')
                            img.save(os.path.join(images_dir, f'{i}.webp'), 'WEBP')
                            img_array = np.array(img)
                            gray_image = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                            edges = cv2.Canny(gray_image, 100, 200)
                            edges_image = Image.fromarray(edges)
                            edges_image.save(os.path.join(conditioning_images_dir, f'{i}.webp'), 'WEBP')
                            out_line = {
                                "text": text.encode("ascii", "ignore").decode().replace("\"", "").replace("'", ""),
                                "image": f'{i}.webp',
                                "conditioning_image": f'{i}.webp'
                            }
                            json_str = json.dumps(out_line)
                            out_file.write(json_str + "\n")

                            i += 1

    print("Processing completed")

import os

images_dir = '/content/mydataset/conditioning_images'

file_to_check = '3.webp'
file_exists = os.path.isfile(os.path.join(images_dir, file_to_check))
print(f"'{file_to_check}' exist in '{images_dir}'? {file_exists}")

process_images(base_dir, images_dir, conditioning_images_dir,'mydataset/train.jsonl')
print("All images processed.")

from google.colab import files
file_path = '/content/mydataset/conditioning_images/4.webp'
files.download(file_path)

# !pip install huggingface_hub

import os
import tempfile
import zipfile
from pathlib import Path
from huggingface_hub import HfApi

class ZipScheduler:
    def __init__(self, images_folder_path, conditioning_images_folder_path, repo_id, token):
        self.images_folder_path = Path(images_folder_path)
        self.conditioning_images_folder_path = Path(conditioning_images_folder_path)
        self.repo_id = repo_id
        self.api = HfApi()
        self.token = token

    def push_to_hub(self):
        self.zip_and_upload(self.images_folder_path, "images.zip")
        self.zip_and_upload(self.conditioning_images_folder_path, "conditioning_images.zip")

    def zip_and_upload(self, folder_path, zip_name):
        files = list(folder_path.glob("*.webp"))
        if len(files) == 0:
            print(f"No files found in {folder_path}")
            return None

        with tempfile.TemporaryDirectory() as tmpdir:
            archive_path = Path(tmpdir) / zip_name
            with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zipf:
                for file in files:
                    zipf.write(filename=file, arcname=file.name)

            self.api.upload_file(
                path_or_fileobj=archive_path,
                path_in_repo=zip_name,
                repo_id=self.repo_id,
                repo_type="dataset",
            )
        print(f"Uploaded {zip_name} to {self.repo_id}")

from huggingface_hub import login
login()

images_folder_path = '/content/mydataset/images'
conditioning_images_folder_path = '/content/mydataset/conditioning_images'
repo_id = "GKYagami/canny-dataset-limited"
token = "" #access token

zip_scheduler = ZipScheduler(images_folder_path, conditioning_images_folder_path, repo_id, token)
zip_scheduler.push_to_hub()

from datasets import load_dataset
dataset = load_dataset("/content/mydataset")

dataset.push_to_hub("GKYagami/canny-dataset-test2")

from datasets import load_dataset
dataset = load_dataset("GKYagami/canny-dataset-limited")