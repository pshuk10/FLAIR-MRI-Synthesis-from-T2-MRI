import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import h5py
import torchvision.transforms.functional as TF
import h5py
import gc
import numpy as np
import deepinv as dinv
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torch.nn.functional as F


path = "/scratch/pranay.shukla.cse24.itbhu/fast_data_256/"

torch.backends.cudnn.benchmark = True



class BraTSPairedDataset(Dataset):
    def __init__(self, processed_dir):
        self.root_dir = processed_dir
        self.files = [f for f in os.listdir(processed_dir) if f.endswith(".pt")]
        print(f"Fast Dataset initialized with {len(self.files)} pre-processed slices.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return torch.load(os.path.join(self.root_dir, self.files[idx]))



DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE      = 256
BATCH_SIZE      = 8
ACCUMULATION_STEPS = 2
EPOCHS          = 60
T               = 1000



model = dinv.models.DiffUNet(
    in_channels=2,
    out_channels=1,
    pretrained=None
).to(DEVICE)

optimizer  = torch.optim.Adam(model.parameters(), lr=1e-5)
mse_loss   = dinv.loss.MSE()
ssim_loss  = dinv.loss.SSIM().to(DEVICE)
scaler     = torch.amp.GradScaler('cuda')



def cosine_beta_schedule(timesteps, s=0.008):
    steps        = timesteps + 1
    x            = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas        = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)

beta          = cosine_beta_schedule(T).to(DEVICE)
alpha         = 1.0 - beta
alpha_hat     = torch.cumprod(alpha, dim=0)

sqrt_alpha_hat           = torch.sqrt(alpha_hat).view(-1, 1, 1, 1).to(DEVICE)
sqrt_one_minus_alpha_hat = torch.sqrt(1.0 - alpha_hat).view(-1, 1, 1, 1).to(DEVICE)



DATA_PATH    = path
dataset      = BraTSPairedDataset(DATA_PATH)
train_loader = DataLoader(
    dataset, batch_size=BATCH_SIZE, shuffle=True,
    pin_memory=True, num_workers=4,
    prefetch_factor=2, persistent_workers=True
)



def get_v_target(x0, noise, t):
    return sqrt_alpha_hat[t] * noise - sqrt_one_minus_alpha_hat[t] * x0

def v_to_noise(v_pred, x_noisy, t):
    """Recover predicted noise from v, used in the DDPM sampler."""
    return sqrt_alpha_hat[t] * v_pred + sqrt_one_minus_alpha_hat[t] * x_noisy

def v_to_x0(v_pred, x_noisy, t):
    """Recover predicted x₀ from v, used for perceptual losses."""
    return sqrt_alpha_hat[t] * x_noisy - sqrt_one_minus_alpha_hat[t] * v_pred



class FrequencyAwareLoss(torch.nn.Module):
    def forward(self, pred, target):
        l1          = F.l1_loss(pred, target)
        pred_mag    = torch.abs(torch.fft.fft2(pred,   norm='ortho'))
        target_mag  = torch.abs(torch.fft.fft2(target, norm='ortho'))
        freq_loss   = F.l1_loss(pred_mag, target_mag)
        return l1 + 0.1 * freq_loss

freq_loss_fn = FrequencyAwareLoss().to(DEVICE)


#TRAINING STARTS
print(f"Starting Training on {DEVICE}...")

for epoch in range(EPOCHS):
    model.train()
    pbar = tqdm(
        train_loader,
        desc=f"Epoch {epoch+1}/60",
        mininterval=10.0,
        maxinterval=60.0,
        ascii=True,
        ncols=80
    )

    for i, batch in enumerate(pbar):
        batch  = batch.to(DEVICE, non_blocking=True)
        flair  = batch[:, 0:1, :, :]
        t2     = batch[:, 1:2, :, :]

        noise  = torch.randn_like(flair)
        t      = torch.randint(0, T, (flair.size(0),), device=DEVICE)

        noised_flair = sqrt_alpha_hat[t] * flair + sqrt_one_minus_alpha_hat[t] * noise

        with torch.amp.autocast(device_type='cuda'):

            
            v_target    = get_v_target(flair, noise, t)          # NEW
            model_input = torch.cat([noised_flair, t2], dim=1)
            v_pred      = model(model_input, t, type_t="timestep")

           
            x_0_pred = v_to_x0(v_pred, noised_flair, t)
            x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

            
            L_v    = mse_loss(v_pred, v_target).mean()

            # NEW LOGIC # At high t, prediction is very noisy, Masking t < 500 fixes the SSIM-on-noise problem.
            low_t_mask = (t < 500).float().view(-1, 1, 1, 1)

            L_freq = freq_loss_fn(x_0_pred * low_t_mask, flair * low_t_mask)
            L_ssim = 1 - ssim_loss(
                x_0_pred * low_t_mask, flair * low_t_mask
            ).mean()


            total_loss = (0.75 * L_v + 0.20 * L_freq + 0.05 * L_ssim)
            total_loss = total_loss / ACCUMULATION_STEPS

        scaler.scale(total_loss).backward()

        if (i + 1) % ACCUMULATION_STEPS == 0:
            #gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        pbar.set_postfix(
            loss=f"{(total_loss.item() * ACCUMULATION_STEPS):.4f}",
            Lv  =f"{L_v.item():.4f}",
            Lf  =f"{L_freq.item():.4f}"
        )

    gc.collect()
    torch.cuda.empty_cache()

    # INFERENCE
    model.eval()
    with torch.inference_mode(), torch.amp.autocast('cuda'):
        rand_idx = np.random.randint(0, len(dataset))
        sample   = dataset[rand_idx].to(DEVICE).unsqueeze(0)

        gt_flair  = sample[:, 0:1, :, :]
        cond_t2   = sample[:, 1:2, :, :]

        x   = torch.randn(1, 1, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)
        fig, axs = plt.subplots(1, 4, figsize=(20, 5))

        axs[0].imshow((cond_t2.squeeze().cpu().numpy() + 1) / 2, cmap="gray")
        axs[0].set_title(f"Random T2 (Scan {rand_idx})")
        axs[0].axis("off")

        display_steps = [0, 200]
        plot_ptr      = 1

        for i in reversed(range(T)):
            t_idx      = torch.full((1,), i, device=DEVICE, dtype=torch.long)
            model_input = torch.cat([x, cond_t2], dim=1)

            
            v_pred_s   = model(model_input, t_idx, type_t="timestep")
            pred_noise = v_to_noise(v_pred_s, x, t_idx)   

            a, ah, b = alpha[i], alpha_hat[i], beta[i]
            z = torch.randn_like(x) if i > 0 else torch.zeros_like(x) #no noise for t=0
            x = (1 / torch.sqrt(a)) * (
                x - ((1 - a) / torch.sqrt(1 - ah)) * pred_noise
            ) + torch.sqrt(b) * z
            x = x.clamp(-1.0, 1.0)

            if i in display_steps:
                res = x.squeeze().cpu().numpy()
                axs[plot_ptr].imshow((res + 1) / 2, cmap="gray")
                axs[plot_ptr].set_title(f"T={i}")
                axs[plot_ptr].axis("off")
                plot_ptr += 1

        axs[3].imshow((gt_flair.squeeze().cpu().numpy() + 1) / 2, cmap="gray")
        axs[3].set_title(f"Flair of T2 (Scan {rand_idx})")
        axs[3].axis("off")

        plt.tight_layout()
        plt.savefig(f"Epoch_{epoch+1}.png", dpi=300, bbox_inches='tight')
        plt.close()

    # Save model
    if (epoch + 1) % 20 == 0:
        torch.save(model.state_dict(), f"brats_diffusion_epoch_{epoch+1}.pth")

print("Finished!")

