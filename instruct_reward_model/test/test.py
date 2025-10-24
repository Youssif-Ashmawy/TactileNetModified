import torch
from diffusers import StableDiffusionInstructPix2PixPipeline
from peft import PeftModel
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from pathlib import Path
import json
import csv
import os
from tqdm import tqdm

# --- Config ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = (512, 512)
SEED = 42

torch.manual_seed(SEED)

def load_lora_adapters(pipe, lora_root: str, merge: bool = True, device: str = "cuda"):
    """
    lora_root should contain:
      - lora_root/unet
      - lora_root/text_encoder
    """
    root = Path(lora_root)
    unet_dir = root / "unet"
    te_dir = root / "text_encoder"

    if unet_dir.exists():
        pipe.unet = PeftModel.from_pretrained(pipe.unet, str(unet_dir)).to(device)
    else:
        print(f"[WARN] UNet adapter not found at: {unet_dir}")

    if te_dir.exists():
        pipe.text_encoder = PeftModel.from_pretrained(pipe.text_encoder, str(te_dir)).to(device)
    else:
        print(f"[WARN] Text-encoder adapter not found at: {te_dir}")

    if merge:
        # Merge LoRA weights into the base modules for faster inference
        if hasattr(pipe.unet, "merge_and_unload"):
            pipe.unet = pipe.unet.merge_and_unload()
        if hasattr(pipe.text_encoder, "merge_and_unload"):
            pipe.text_encoder = pipe.text_encoder.merge_and_unload()

    return pipe

# --- Paths ---
MODELS = {
    "baseline": None,
    # "15_epochs_reward_weighted_mse_clip+lpips": "/home/student/khan/youssif/instruct_reward_model/train_results/15_epochs_clip+lpips/lora_adapters",
    # "30_epochs_reward_weighted_mse_clip+lpips": "/home/student/khan/youssif/instruct_reward_model/train_results/30_epochs_clip+lpips/lora_adapters"
    "30_epochs_clip+lpips": "/home/student/khan/youssif/instruct_reward_model/train_results/30_epochs_clip+lpips/lora_adapters"
}

MODEL_PATH = "/home/student/khan/youssif/pix2pix_baseline/15k_steps"
TEST_JSONL = "/home/student/khan/youssif/instruct_reward_model/test/test.jsonl"
OUTPUT_DIR = Path("/home/student/khan/youssif/instruct_reward_model/test_results/testing_text_encoder_adapters/")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- CLIP Reward Model ---
class CLIPRewardModel:
    def __init__(self):
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def score(self, images, texts):
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.logits_per_image.squeeze().tolist()

# --- Load Test Data ---
def load_test_set(path):
    samples = []
    with open(path) as f:
        for line in f:
            data = json.loads(line)
            samples.append({
                "input_image": data["input_image"],
                "prompt": data["feedback_text"],
                "category": data.get("Category", "unknown")
            })
    return samples

# --- Inference Function ---
def generate_image(pipe, image_path, prompt):
    image = Image.open(image_path).convert("RGB").resize(IMAGE_SIZE)
    generator = torch.Generator(DEVICE).manual_seed(SEED)
    with torch.no_grad():
        result = pipe(prompt=prompt, image=image, strength=0.8, guidance_scale=10, num_inference_steps=30, generator=generator)
    return result.images[0].convert("RGB")

# --- Main Evaluation ---
def main():
    test_samples = load_test_set(TEST_JSONL)
    scorer = CLIPRewardModel()

    for name, lora_path in MODELS.items():
        print(f"\nEvaluating model: {name}")
        model_output_dir = OUTPUT_DIR / name
        model_output_dir.mkdir(exist_ok=True)

        pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float32,
            safety_checker=None
        ).to(DEVICE)

        if lora_path:
            pipe = load_lora_adapters(pipe, lora_path, merge=True, device=DEVICE)


        pipe.unet.eval()
        pipe.vae.eval()
        pipe.text_encoder.eval()

        results = []

        for idx, sample in enumerate(tqdm(test_samples)):
            try:
                gen_img = generate_image(pipe, sample["input_image"], sample["prompt"])
                score = scorer.score([gen_img], [sample["prompt"]])
                out_path = model_output_dir / f"{idx:04d}.png"
                gen_img.save(out_path)
                results.append({
                    "idx": idx,
                    "category": sample["category"],
                    "prompt": sample["prompt"],
                    "score": score,
                    "image_path": str(out_path)
                })
            except Exception as e:
                print(f"Error on sample {idx}: {e}")

        if results:
            csv_path = model_output_dir / "results.csv"
            with open(csv_path, "w", newline="") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
        else:
            print(f"No results to save for model {name}")

if __name__ == "__main__":
    main()
