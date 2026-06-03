import torch

dtype = torch.bfloat16
device = "npu:2" # Select the correct device
from diffusers import HunyuanVideo15ImageToVideoPipeline, attention_backend
from diffusers.utils import export_to_video, load_image

pipe = HunyuanVideo15ImageToVideoPipeline.from_pretrained("/data/weights/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled", torch_dtype=dtype)
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()

generator = torch.Generator(device=device).manual_seed(1)
image = load_image("media/shanghai2.jpg")
prompt = "A rainy summer evening in Shanghai, 2045. The camera begins high above the Huangpu River, gliding between towering glass skyscrapers covered in animated neon calligraphy. Autonomous ferries leave glowing trails on the water below. As the camera descends, it follows a young woman in a crimson coat walking through a crowded skybridge marketplace suspended between buildings. Steam rises from street-food stalls, holographic advertisements reflect in puddles, and drones weave through the air carrying packages. The camera circles around her as she stops to look at the illuminated skyline of Pudong, then slowly pulls back to reveal the vast futuristic metropolis stretching to the horizon. Ultra-realistic, cinematic lighting, volumetric fog, dynamic reflections, subtle camera shake, shallow depth of field, 8K quality, smooth drone movement, atmospheric cyberpunk mood."

with attention_backend("native"): # "_native_npu" also works, but it is slower for some reason, and has OOM errors for bigger number of frames
    video = pipe(
        prompt=prompt,
        image=image,
        generator=generator,
        num_frames=121,
        num_inference_steps=12,
    ).frames[0]
export_to_video(video, "/tmp/output.mp4", fps=24)
