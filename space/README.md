---
title: Hindi Handwriting Generator
emoji: ✍️
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: mit
short_description: Handwritten Hindi words in 12 writers' styles
models:
  - AdityaRajArora/hindi-handwriting-generator
preload_from_hub:
  - AdityaRajArora/hindi-handwriting-generator
  - stabilityai/sd-vae-ft-mse diffusion_pytorch_model.safetensors 31f26fdeee1355a5c34592e401dd41e45d25a493
  - google/canine-c config.json,model.safetensors dc0eaffdff3fa9161613311c7096eeb3e133ee19
---

Demo of the [Hindi handwriting generator](https://huggingface.co/AdityaRajArora/hindi-handwriting-generator). Code, results and limitations: [GitHub](https://github.com/aditya-raj-arora/hindi-handwriting-generator).
