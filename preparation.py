import os
import h5py
import torch
import torch.nn.functional as F
from tqdm import tqdm

RAW_DATA_PATH  = "/home/pranay.shukla.cse24.itbhu/BraTS2020_training_data/content/data/"
FAST_DATA_PATH = "/scratch/pranay.shukla.cse24.itbhu/fast_data_256/"
IMG_SIZE       = 256


def create_fast_dataset(source_dir, target_dir, img_size=IMG_SIZE):
    os.makedirs(target_dir, exist_ok=True)

    files = [f for f in os.listdir(source_dir)
             if f.endswith(".h5") and
             65 <= int(f.split("_")[-1].replace(".h5", "")) <= 95]

    print(f"Converting {len(files)} slices to Fast Torch format...")

    for f_name in tqdm(files):
        with h5py.File(os.path.join(source_dir, f_name), "r") as f:
            img_data = f["image"]
            flair_np = img_data[..., 3].astype("float32")
            t2_np    = img_data[..., 2].astype("float32")

        pair = []
        for img_np in [flair_np, t2_np]:
            img_t = torch.from_numpy(img_np).float().unsqueeze(0)  # (1, H, W)

            v_min = img_t.min()
            v_max = img_t.max()
            denom = v_max - v_min

            if denom < 1e-8:
                img_t = torch.full((1, img_size, img_size), -1.0)
            else:
                img_t = (img_t - v_min) / denom   # [0, 1]
                img_t = img_t * 2 - 1              # [-1, 1]
                img_t = F.interpolate(
                    img_t.unsqueeze(0),
                    size=(img_size, img_size),
                    mode="bilinear",
                    align_corners=False
                ).squeeze(0)

            pair.append(img_t)

        combined  = torch.cat(pair, dim=0)   # (2, 256, 256)
        save_path = os.path.join(target_dir, f_name.replace(".h5", ".pt"))
        torch.save(combined, save_path)


if __name__ == "__main__":
    create_fast_dataset(RAW_DATA_PATH, FAST_DATA_PATH)
