import torch
from torchvision import transforms
import json
from pathlib import Path
from typing import List, Dict
from PIL import Image
from datasets import Dataset, Features, Image as ImageFeature, Value
from transformers import CLIPProcessor, CLIPModel, get_scheduler
from diffusers import StableDiffusionImg2ImgPipeline
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from torch.nn import functional as F
from torch.utils.data import DataLoader
import wandb
from tqdm import tqdm
import random
from torchvision.transforms import Compose, ToTensor, Normalize
import time 
from datetime import datetime
import os
import lpips                   
import piq  
import itertools                     


# Config
MODEL_PATH = "/home/student/khan/youssif/pix2pix_baseline/15k_steps"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
IMAGE_SIZE = (512, 512)
NUM_EPOCHS = 30 
LEARNING_RATE = 5e-5 #1e-5

# Reward setup
REWARD_TYPE = "clip+lpips"      # "clip", "lpips", "ssim", "pixel", "clip+lpips", "clip+ssim", "clip+pixel"
REWARD_WEIGHTS = {
    "clip": 0.6, # adjust this back to 0.6
    "lpips": 0.4, #adjsut this back to 0.4
    "ssim": 0.4, 
    "pixel": 0.4,
}

wandb.init(project="tactile-dpo-training")

# ----------------------
# 1. Load Dataset
# ----------------------
def load_image_pairs(jsonl_path: Path) -> List[Dict]:
    pairs = []
    with open(jsonl_path) as f:
        for line in f:
            try:
                data = json.loads(line)
                rating = 1 if data["rating"].lower() == "accept" else 0
                input_img_path = Path(data["input_image"])
                gen_img_path = Path(data["generated_image"])

                if not input_img_path.exists() or not gen_img_path.exists():
                    continue

                pairs.append({
                    "input_image": Image.open(input_img_path).convert("RGB").resize(IMAGE_SIZE),
                    "generated_image": Image.open(gen_img_path).convert("RGB").resize(IMAGE_SIZE),
                    "instruction": data["feedback_text"] if data["feedback_text"].lower() != "nan" else "",
                    "rating": rating
                })
            except Exception as e:
                print(f"Error: {e}")
    return pairs

dataset_features = Features({
    "input_image": ImageFeature(),
    "generated_image": ImageFeature(),
    "instruction": Value("string"),
    "rating": Value("int32")
})

vae_preprocess = Compose([
    ToTensor(),  
    Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# ----------------------
# 2. Reward Model
# ----------------------
class CLIPRewardModel:
    def __init__(self):
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def calculate_reward(self, images: List[Image.Image], texts: List[str]) -> torch.Tensor:
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        with torch.no_grad():
            outputs = self.model(**inputs)
            sims = outputs.logits_per_image  
            diagonal = sims.diagonal()     
            return diagonal

reward_model = CLIPRewardModel()

augment_ref = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    transforms.GaussianBlur(kernel_size=3),
])

augment_tgt = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),  # no saturation jitter here
])


def collate_fn(batch: List[Dict]) -> Dict:
    augmented = []
    for item in batch:
        augmented.append(item)
        augmented.append({
            "input_image": augment_ref(item["input_image"]),
            "generated_image": augment_tgt(item["generated_image"]),
            "instruction": item["instruction"],
            "rating": item["rating"]
        })

    return {
        "input_images": [x["input_image"] for x in augmented],
        "generated_images": [x["generated_image"] for x in augmented],
        "instructions": [x["instruction"] for x in augmented],
        "ratings": [x["rating"] for x in augmented], 
    }

class RewardSuite:
    def __init__(self):
        self.clip = CLIPRewardModel()
        self.lpips = lpips.LPIPS(net='vgg').to(DEVICE).eval()
        self.ssim = piq.ssim

    @staticmethod
    def pil_to_tensor_01(img: Image.Image) -> torch.Tensor:
        return transforms.functional.to_tensor(img).unsqueeze(0).to(DEVICE) 

    @staticmethod
    def pil_to_tensor_vae(imgs: List[Image.Image]) -> torch.Tensor:
        t = [vae_preprocess(im) for im in imgs]
        return torch.stack(t).to(DEVICE)

    def get_clip_reward(self, gen_imgs, texts) -> torch.Tensor:
        return self.clip.calculate_reward(gen_imgs, texts)

    def get_lpips_reward(self, inp_imgs, gen_imgs) -> torch.Tensor:
        with torch.no_grad():
            d = []
            for a, b in zip(inp_imgs, gen_imgs):
                A = transforms.functional.to_tensor(a).unsqueeze(0).to(DEVICE)  # 0..1
                B = transforms.functional.to_tensor(b).unsqueeze(0).to(DEVICE)
                A = A * 2 - 1  # -> [-1,1]
                B = B * 2 - 1
                d.append(self.lpips(A, B).squeeze())
            d = torch.stack(d).to(DEVICE)
            d = torch.clamp(d, 0.0, 1.0)
            reward = 1.0 - d
        return reward


    def get_pixel_reward(self, inp_imgs, gen_imgs) -> torch.Tensor:
        with torch.no_grad():
            A = self.pil_to_tensor_vae(inp_imgs)
            B = self.pil_to_tensor_vae(gen_imgs)
            mse = F.mse_loss(A, B, reduction='none').mean(dim=(1,2,3))
            mse = torch.clamp(mse, 0.0, 1.0)
            reward = 1.0 - mse
        return reward

    def get_ssim_reward(self, inp_imgs, gen_imgs) -> torch.Tensor:
        with torch.no_grad():
            vals = []
            for a, b in zip(inp_imgs, gen_imgs):
                A = self.pil_to_tensor_01(a)
                B = self.pil_to_tensor_01(b)
                vals.append(self.ssim(A, B, data_range=1.0).squeeze())
            return torch.stack(vals).to(DEVICE)

    def get_saturation_reward(self, imgs) -> torch.Tensor:
        # High when images are closer to grayscale
        with torch.no_grad():
            vals = []
            for im in imgs:
                t = transforms.functional.to_tensor(im).to(DEVICE)  # [3,H,W], 0..1
                mx, mn = t.max(dim=0).values, t.min(dim=0).values
                delta = mx - mn + 1e-6
                v = mx + 1e-6
                s = (delta / v).mean()      # mean HSV-like saturation proxy
                vals.append(1.0 - s)        # higher reward for lower saturation
            return torch.stack(vals).to(DEVICE)

    def get_combined_reward(self, inp_imgs, gen_imgs, texts, kind: str, weights: Dict[str, float]) -> torch.Tensor:
        kind = kind.lower()
        if "+" not in kind:
            if kind == "clip":  return self.get_clip_reward(gen_imgs, texts)
            if kind == "lpips": return self.get_lpips_reward(inp_imgs, gen_imgs)
            if kind == "pixel": return self.get_pixel_reward(inp_imgs, gen_imgs)
            if kind == "ssim":  return self.get_ssim_reward(inp_imgs, gen_imgs)
            if kind == "sat":    return self.get_saturation_reward(gen_imgs)
            raise ValueError(f"Unknown REWARD_TYPE: {kind}")

        parts = [k.strip() for k in kind.split("+")]
        w_sum = sum(weights.get(p, 0.0) for p in parts)
        if w_sum <= 0:
            raise ValueError("Combined reward has zero total weight.")
        norm = {p: weights.get(p, 0.0)/w_sum for p in parts}

        total = None
        for p in parts:
            if p == "clip":   r = self.get_clip_reward(gen_imgs, texts)
            elif p == "lpips": r = self.get_lpips_reward(inp_imgs, gen_imgs)
            elif p == "pixel": r = self.get_pixel_reward(inp_imgs, gen_imgs)
            elif p == "ssim":  r = self.get_ssim_reward(inp_imgs, gen_imgs)
            elif p == "sat":   r = self.get_saturation_reward(gen_imgs)
            else: raise ValueError(f"Unknown combo part: {p}")
            total = r*norm[p] if total is None else total + r*norm[p]
        return total

reward_suite = RewardSuite()

# ----------------------
# 3. Custom Training Loop
# ----------------------
def prepare_unet_for_lora(unet):
    return prepare_model_for_kbit_training(unet)

# ----------------------
# Loss Variants
# ----------------------
def mse_loss_fn(pred, target, **kwargs):
    return F.mse_loss(pred, target)

def clip_weighted_mse_loss(pred, target, ratings, **kwargs):
    accepted_mask = torch.tensor(ratings, device=DEVICE, dtype=torch.bool)
    loss_weights = torch.where(
        accepted_mask,
        torch.tensor(0.5, device=DEVICE),
        torch.tensor(2.0, device=DEVICE)
    )
    base_loss = F.mse_loss(pred, target)
    return base_loss * loss_weights.mean()


def reward_weighted_mse_loss(pred, target, rewards=None, **kwargs):
    rewards = rewards.to(device=pred.device, dtype=pred.dtype)  
    base_loss = F.mse_loss(pred, target, reduction='none')  
    weight = rewards.reshape(-1, 1, 1, 1)  
    return (base_loss * weight).mean()

def inverse_reward_loss(pred, target, rewards=None, **kwargs):
    rewards = rewards.to(device=pred.device, dtype=pred.dtype)
    base_loss = F.mse_loss(pred, target, reduction='none')
    inverse_weight = (1.0 - rewards).unsqueeze(1).unsqueeze(2).unsqueeze(3)
    return (base_loss * inverse_weight).mean()

def margin_reward_loss(pred, target, rewards=None, **kwargs):
    rewards = rewards.to(device=pred.device, dtype=pred.dtype)
    base_loss = F.mse_loss(pred, target, reduction='none')
    margin = 0.2
    clipped = torch.clamp(margin - rewards.unsqueeze(1).unsqueeze(2).unsqueeze(3), min=0)
    return (base_loss * clipped).mean()

# Update map:
loss_fn_map = {
    "mse": mse_loss_fn,
    "clip_weighted_mse": clip_weighted_mse_loss,
    "reward_weighted_mse": reward_weighted_mse_loss,
    "inverse_reward_loss": inverse_reward_loss,
    "margin_reward_loss": margin_reward_loss
}

def custom_train_loop(pipe, dataset, run_name, loss_type="clip_weighted_mse", num_epochs=NUM_EPOCHS):
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    trainable_params = itertools.chain(
        (p for p in pipe.unet.parameters() if p.requires_grad),
        (p for p in pipe.text_encoder.parameters() if p.requires_grad),
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE)

    scheduler = get_scheduler("cosine", optimizer, num_warmup_steps=10, num_training_steps=len(dataloader) * num_epochs)
    pipe.unet.train()
    pipe.text_encoder.train() 


    start_time = time.time()  # Start timing
    for epoch in range(num_epochs):
        for step, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")):
            input_imgs_pil = batch["input_images"]
            gen_imgs_pil   = batch["generated_images"]
            instructions   = batch["instructions"]
            ratings        = batch["ratings"]

            rewards = reward_suite.get_combined_reward(
                input_imgs_pil, gen_imgs_pil, instructions,
                kind=REWARD_TYPE, weights=REWARD_WEIGHTS
            )
            assert rewards.shape[0] == len(gen_imgs_pil), f"rewards {rewards.shape} vs batch {len(gen_imgs_pil)}"


            # input_images = [vae_preprocess(img).to(device=DEVICE, dtype=torch.float32) for img in batch["input_images"]] 
            # input_images = torch.stack(input_images)  # shape: [B, 3, 512, 512]

            # VAE encode both; NOISE THE TARGET
            ref_images = torch.stack([vae_preprocess(x) for x in input_imgs_pil]).to(DEVICE)
            tgt_images = torch.stack([vae_preprocess(x) for x in gen_imgs_pil]).to(DEVICE)

            with torch.no_grad():
                ref_latents = pipe.vae.encode(ref_images).latent_dist.sample() * 0.18215
                tgt_latents = pipe.vae.encode(tgt_images).latent_dist.sample() * 0.18215

            # latents = latents.to(dtype=torch.float32)
            timesteps = torch.randint(
                0,
                pipe.scheduler.config.num_train_timesteps,
                (tgt_latents.shape[0],),
                device=DEVICE,
                dtype=torch.long
            )
            noise = torch.randn_like(tgt_latents).to(dtype=torch.float32, device=DEVICE)
            noisy_tgt = pipe.scheduler.add_noise(tgt_latents, noise, timesteps)
            # latents = latents.to(device=DEVICE, dtype=torch.float32)
            # noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)
            text_inputs = pipe.tokenizer(batch["instructions"], padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors="pt").to(DEVICE)
            encoder_hidden_states = pipe.text_encoder(**text_inputs).last_hidden_state
            encoder_hidden_states = encoder_hidden_states.to(device=DEVICE, dtype=torch.float32)

            # --- choose correct UNet input (4 or 8 chans)
            in_ch = pipe.unet.config.in_channels
            if in_ch == 4:
                latent_model_input = noisy_tgt
            elif in_ch == 8:
                latent_model_input = torch.cat([noisy_tgt, ref_latents], dim=1)
            else:
                raise ValueError(f"Unexpected in_channels={in_ch}")

            noise_pred = pipe.unet(
                latent_model_input,  
                timesteps,  
                encoder_hidden_states=encoder_hidden_states 
            ).sample

            # --- one-time debug (avoids log spam)
            if epoch == 0 and step == 0:
                tqdm.write(f"UNet in_channels: {in_ch}")
                tqdm.write(f"latent_model_input: {tuple(latent_model_input.shape)}")
                tqdm.write(f"noise_pred/noise: {tuple(noise_pred.shape)} {tuple(noise.shape)}")
            assert noise_pred.shape == noise.shape, "UNet output must match noise target."
            

            loss_fn = loss_fn_map[loss_type]
            # Dynamically check if loss function takes "rewards"
            loss_kwargs = {}
            if "rewards" in loss_fn.__code__.co_varnames:
                loss_kwargs["rewards"] = rewards.detach().to(noise_pred.dtype).to(noise_pred.device)

            if "ratings" in loss_fn.__code__.co_varnames:
                loss_kwargs["ratings"] = ratings

            final_loss = loss_fn(noise_pred, noise, **loss_kwargs)
            final_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            wandb.log({"loss": final_loss.item()})
    
    end_time = time.time()  # End timing
    total_time = end_time - start_time
    output_dir = Path(f"/home/student/khan/youssif/instruct_reward_model/train_results/{run_name}") #Changing the folder's name for each epoch set
    output_dir.mkdir(parents=True, exist_ok=True)

    adapter_root = output_dir / "lora_adapters"
    (adapter_root / "unet").mkdir(parents=True, exist_ok=True)
    (adapter_root / "text_encoder").mkdir(parents=True, exist_ok=True)

    pipe.unet.save_pretrained(str(adapter_root / "unet"))
    pipe.text_encoder.save_pretrained(str(adapter_root / "text_encoder"))


    # Save training metadata
    result_log = {
        "run_name": run_name,
        "loss_type": loss_type,
        "reward_type": REWARD_TYPE,
        "num_epochs": num_epochs,
        "total_time_sec": round(total_time, 2),
        "final_loss": final_loss.item(),
        "timestamp": datetime.now().isoformat()
    }

    with open(output_dir / "results.jsonl", "a") as f:
        f.write(json.dumps(result_log) + "\n")

    print(f"✅ Training completed. Adapter saved to {adapter_root}")
    print(f"📝 Log written to {output_dir / 'results.jsonl'}")

# ----------------------
# 4. Main
# ----------------------
def main():
    run_name = input("Enter run name (no spaces): ").strip()
    jsonl_path = Path("./training_dataset.jsonl") 
    pairs = load_image_pairs(jsonl_path)
    if not pairs:
        raise ValueError("No valid pairs found.")
    dataset = Dataset.from_list(pairs, features=dataset_features)
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float32
    ).to(DEVICE)

    pipe.unet = prepare_unet_for_lora(pipe.unet)
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["to_q", "to_k", "to_v"],
        layers_to_transform=list(range(16)),
        lora_dropout=0.1,
        bias="none",
        fan_in_fan_out=False
    )
    pipe.unet = get_peft_model(pipe.unet, lora_config)
    pipe.unet = pipe.unet.to(device=DEVICE, dtype=torch.float32)

    lora_config_te = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],  # CLIPTextModel attn projections
        lora_dropout=0.1,
        bias="none",
        fan_in_fan_out=False,
    )
    pipe.text_encoder = get_peft_model(pipe.text_encoder, lora_config_te)
    pipe.text_encoder = pipe.text_encoder.to(device=DEVICE, dtype=torch.float32)

    pipe.vae.requires_grad_(False)
    # pipe.text_encoder.requires_grad_(True)
    loss_type = "reward_weighted_mse"  # change loss function here.
    # options: "mse", "clip_weighted_mse", "reward_weighted_mse", "inverse_reward_loss", "margin_reward_loss"
    custom_train_loop(pipe, dataset, run_name=run_name, loss_type=loss_type)

if __name__ == "__main__":
    main()
