# Text_Image_Generation_CPU.py

from diffusers import StableDiffusionPipeline
import torch

# -----------------------------
# 1️⃣ Set device
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# 2️⃣ Load the Stable Diffusion pipeline
# -----------------------------
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32  # Use float32 for CPU to avoid float16 errors
)
pipe = pipe.to(device)

# -----------------------------
# 3️⃣ Define a concise, CLIP-compatible prompt (<77 tokens)
# -----------------------------
prompt = (
    "A cozy indoor room with a cat sitting on a chair and another cat on a top shelf, "
    "soft warm lighting, playful and calm atmosphere"
)

# -----------------------------
# 4️⃣ Generate the image
# -----------------------------
image = pipe(prompt).images[0]

# -----------------------------
# 5️⃣ Save the output
# -----------------------------
image.save("cat_scene.png")

print("✅ Image generated and saved as cat_scene.png")

