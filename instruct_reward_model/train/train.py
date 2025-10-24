# Instructions: Please update the best hyperparameters from draft 1 tests.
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
 
 # train.py
# Config
MODEL_PATH = "runwayml/stable-diffusion-v1-5"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
IMAGE_SIZE = (512, 512)
NUM_EPOCHS = 1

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

augment = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.1, 0.1, 0.1),
])

def collate_fn(batch: List[Dict]) -> Dict:
    augmented = []
    for item in batch:
        augmented.append(item)
        augmented.append({
            "input_image": augment(item["input_image"]),
            "generated_image": augment(item["generated_image"]),
            "instruction": item["instruction"],
            "rating": item["rating"]
        })

    rewards = reward_model.calculate_reward(
        [x["generated_image"] for x in augmented],
        [x["instruction"] for x in augmented]
    )

    return {
        "input_images": [x["input_image"] for x in augmented],
        "generated_images": [x["generated_image"] for x in augmented],
        "instructions": [x["instruction"] for x in augmented],
        "ratings": [x["rating"] for x in augmented], 
        "rewards": rewards.squeeze().detach().cpu() 
    }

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
    rewards = rewards.to(device=pred.device, dtype=pred.dtype)  # <- FIX: move to same device
    base_loss = F.mse_loss(pred, target, reduction='none')  # shape: [B, C, H, W]
    weight = rewards.reshape(-1, 1, 1, 1)  # broadcast shape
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

def custom_train_loop(pipe, dataset, reward_model, run_name, loss_type="clip_weighted_mse", num_epochs=NUM_EPOCHS):
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    optimizer = torch.optim.AdamW(pipe.unet.parameters(), lr=1e-5)
    scheduler = get_scheduler("cosine", optimizer, num_warmup_steps=10, num_training_steps=len(dataloader) * num_epochs)
    pipe.unet.train()

    start_time = time.time()  # Start timing
    for epoch in range(num_epochs):
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            input_images = [vae_preprocess(img).to(device=DEVICE, dtype=torch.float32) for img in batch["input_images"]] 
            input_images = torch.stack(input_images)  # shape: [B, 3, 512, 512]
            with torch.no_grad():
                latents = pipe.vae.encode(input_images).latent_dist.sample()
                latents = latents * 0.18215
            latents = latents.to(dtype=torch.float32)
            timesteps = torch.randint(
                0,
                pipe.scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                device=DEVICE,
                dtype=torch.long
            )
            noise = torch.randn_like(latents).to(dtype=torch.float32, device=DEVICE)
            latents = latents.to(device=DEVICE, dtype=torch.float32)
            noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)
            text_inputs = pipe.tokenizer(batch["instructions"], padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                encoder_hidden_states = pipe.text_encoder(**text_inputs).last_hidden_state
            encoder_hidden_states = encoder_hidden_states.to(device=DEVICE,dtype=torch.float32)
            noise_pred = pipe.unet(
                noisy_latents,  
                timesteps,  
                encoder_hidden_states=encoder_hidden_states 
            ).sample
            loss_fn = loss_fn_map[loss_type]
            loss_fn = loss_fn_map[loss_type]

            # Dynamically check if loss function takes "rewards"
            loss_kwargs = {}
            if "rewards" in loss_fn.__code__.co_varnames:
                loss_kwargs["rewards"] = batch["rewards"]
            if "ratings" in loss_fn.__code__.co_varnames:
                loss_kwargs["ratings"] = batch["ratings"]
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
    adapter_path = output_dir / "./lora_adapters"
    pipe.unet.save_pretrained(str(adapter_path))
    
    # Save training metadata
    result_log = {
        "run_name": run_name,
        "loss_type": loss_type,
        "num_epochs": num_epochs,
        "total_time_sec": round(total_time, 2),
        "final_loss": final_loss.item(),
        "timestamp": datetime.now().isoformat()
    }

    with open(output_dir / "results.jsonl", "a") as f:
        f.write(json.dumps(result_log) + "\n")

    print(f"✅ Training completed. Adapter saved to {adapter_path}")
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
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    loss_type = "mse"  # change loss function here.
    # options: "mse", "clip_weighted_mse", "reward_weighted_mse", "inverse_reward_loss", "margin_reward_loss"
    custom_train_loop(pipe, dataset, reward_model, run_name=run_name, loss_type=loss_type)

if __name__ == "__main__":
    main()
