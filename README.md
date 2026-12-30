# Hindi handwriting generator

Type a Hindi word, choose one of 12 writers, and get an image of that word in that writer's hand. It works for words the model has never seen.

**[Try it in your browser](https://huggingface.co/spaces/AdityaRajArora/hindi-handwriting-generator)** (free; the first start can take a minute)

![The word हिंदुस्तान drawn in the style of each of the 12 writers](docs/images/writers.png)

*One generated word, all 12 writer styles, first try with seed 0.*

A separately trained recogniser misreads **10.2%** of generated unseen words, against **13.8%** of real handwriting put through the same image compressor. [What that does and doesn't mean](#results).

## Samples

In each pair, the left image is a real one by that writer and the right one is generated. The words were picked at random from the test set, not by hand.

![Eight random test words, real and generated](docs/images/random.png)

Random failures, with what the recogniser read. In some the drawing is wrong, in others the recogniser is:

![Eight random misread words, real and generated](docs/images/misread.png)

## Run it yourself

Tested with Python 3.14 on Linux (WSL2). An NVIDIA GPU helps (about 4 seconds for four images on a laptop RTX 5070 Ti), but it also runs on a CPU (about 15 seconds).

```bash
git clone https://github.com/aditya-raj-arora/hindi-handwriting-generator
cd hindi-handwriting-generator
python3 -m venv .venv && .venv/bin/pip install uv
.venv/bin/uv pip install --python .venv/bin/python -r requirements-torch.txt   # CUDA 13.4; without a GPU: torch and torchvision from PyPI
.venv/bin/uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/uv pip install --python .venv/bin/python --no-deps -e .
```

Start the demo and open the address it prints. The [weights](https://huggingface.co/AdityaRajArora/hindi-handwriting-generator) download by themselves:

```bash
.venv/bin/python app.py
```

![The demo page](docs/images/demo.png)

Or from Python:

```python
from hhw.handwriter import Handwriter

writer = Handwriter.load("AdityaRajArora/hindi-handwriting-generator")
images = writer.draw(["नमस्ते", "हिंदी"], writer=5, seed=0)  # uint8 array, (2, 64, 256)
print(writer.read(images))                               # what the recogniser sees
```

The first start downloads about 1.1 GB: our weights, the VAE and CANINE.

## How it works

1. **Text:** the frozen CANINE model turns the word's Unicode characters into features. On unseen words this beat one token per akshara (written syllable): 21.5% against 24.5% misread after 15,000 steps.
2. **Drawing:** a U-Net with 47M weights starts from noise and moves step by step to a compressed image of the word (flow matching), guided by the text features and the writer number.
3. **Image:** the Stable Diffusion VAE turns that into a 64x256 picture.
4. **Judging:** a CRNN with CTC, trained only on real images, reads the result.

Words, not images, are split into train, validation and test (7,503 / 938 / 938 word groups), so test words never appear in training. All choices were made on validation words. Training took about 4 hours for the generator and 30 minutes for the recogniser on a laptop GPU with 12 GB.

## Results

Test set: 9,540 images of 947 words that never occur in training. The settings were fixed before the test set was read, and it was read once. The judge is a separate recogniser trained on real images only.

| Words misread (WER) / characters wrong (CER), % | Real images | Real, after the VAE | Generated |
|---|---|---|---|
| **All unseen words** | 12.4 / 2.96 | 13.8 / 3.36 | **10.2 / 2.70** |
| All aksharas occur in training | 10.2 / 2.34 | 11.7 / 2.72 | 7.8 / 1.87 |
| With an akshara not in training | 33.4 / 7.55 | 33.4 / 8.13 | 33.4 / 8.90 |
| Words seen in training (2,000 images) | 7.5 / 1.65 | 8.4 / 1.93 | 4.6 / 1.11 |

- **Better than real does not mean more realistic.** Generated writing is easier for this judge to read. Real images also include messy writing and odd labels.
- "After the VAE" means real images passed through the same image compressor the generator uses. That is the fair comparison.
- **Writer style:** a separate classifier names the requested writer for 96.8% of generated images (real images after the VAE: 97.0%).
- **Image quality:** FID 7.5 against real test images. Other real images score 3.0, and 6.6 after the VAE. FID uses a network trained on photos, so don't compare these values with other papers.
- **Copying:** in 400 word-and-writer pairs, generated images were about as close to the nearest real training image as two real copies are to each other (median 0.40 against 0.37, 1 = identical). One overlap measure found no sign of wholesale copying.

Everything comes from one training run with one seed.

## Limitations

- **Single words only**, in a 64x256 grayscale image. No sentences.
- **Only the 12 writers in the dataset.** It can't imitate anyone else's handwriting. Writers 9 and 11 are imitated less well (about 80% recognised).
- **Very long words often fail.** Two test words had 8 or more aksharas, and no generated copy of either was read correctly. Words of 6 or 7 aksharas are fine if all their aksharas occur in training, but 70% are misread if one doesn't (30 images).
- **Rare conjuncts** can lose or merge parts. Chandrabindu is weak too: 36% of those aksharas are misread, though real ones are nearly as bad (38%).
- The score depends on one recogniser. Tests showed that it overlooks 7 to 9% of missing dots. In a check by eye of 96 generated images that it had read correctly, no dot was missing.

## Train it yourself

Download the data and the two pretrained models, then run the steps in order:

```bash
hf download c3rl/IIIT-INDIC-HW-WORDS-Hindi --repo-type dataset --local-dir data/raw/hf_mirror
hf download google/canine-c config.json model.safetensors --local-dir checkpoints/pretrained/canine_c
hf download stabilityai/sd-vae-ft-mse diffusion_pytorch_model.safetensors --local-dir checkpoints/pretrained/sd_vae_ft_mse
mv checkpoints/pretrained/sd_vae_ft_mse/diffusion_pytorch_model.safetensors checkpoints/pretrained/sd_vae_ft_mse/model.safetensors
```

| Step | Script in `scripts/` |
|---|---|
| Decode images, statistics, splits | `prepare_data.py`, `data_report.py` |
| True writer of each image, final table | `get_writer_ids.py`, `build_manifest.py` |
| Trim margins | `trim_images.py` |
| Recogniser | `train_recogniser.py` |
| Generator inputs | `canine_features.py`, `encode_latents.py` |
| Generator | `train_generator.py --config configs/full_canine.yaml` |
| Evaluation | `train_writer_reader.py`, `evaluate.py --split test`, `evaluation_report.py --split test` |
| Weights for release | `export_release.py` |

Training scripts resume from their last checkpoint. Tests: `.venv/bin/python -m pytest`.

## Data and licences

Trained on **IIIT-INDIC-HW-WORDS-Hindi** from IIIT Hyderabad ([dataset page](https://ilocr.iiit.ac.in/dataset/18/)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made to the data: images trimmed, resized to 64x256 and converted to grayscale; 11 labels corrected; blank images, malformed labels and images with printed lines left out of generator training. The dataset's authors have not endorsed this project.

| Part | Licence |
|---|---|
| Code | MIT |
| Generator and recogniser weights, sample images | CC BY 4.0 |
| [`stabilityai/sd-vae-ft-mse`](https://huggingface.co/stabilityai/sd-vae-ft-mse), downloaded on first use | MIT |
| [`google/canine-c`](https://huggingface.co/google/canine-c), downloaded on first use | Apache-2.0 |

Please cite the dataset's papers:

- S. Gongidi and C. V. Jawahar, "IIIT-INDIC-HW-WORDS: A Dataset for Indic Handwritten Text Recognition", ICDAR 2021
- K. Dutta, P. Krishnan, M. Mathew and C. V. Jawahar, "Offline Handwriting Recognition on Devanagari Using a New Benchmark Dataset", DAS 2018
- K. Dutta, P. Krishnan, M. Mathew and C. V. Jawahar, "Towards Spotting and Recognition of Handwritten Words in Indic Scripts", ICFHR 2018

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{gongidi2021iiit,
  title={{IIIT-INDIC-HW-WORDS}: A Dataset for Indic Handwritten Text Recognition},
  author={Gongidi, Santhoshini and Jawahar, CV},
  booktitle={Document Analysis and Recognition--ICDAR 2021},
  pages={444--459}, year={2021}, organization={Springer}}
@inproceedings{dutta2018offline,
  title={Offline handwriting recognition on Devanagari using a new benchmark dataset},
  author={Dutta, Kartik and Krishnan, Praveen and Mathew, Minesh and Jawahar, CV},
  booktitle={2018 13th IAPR International Workshop on Document Analysis Systems (DAS)},
  pages={25--30}, year={2018}, organization={IEEE}}
@inproceedings{dutta2018towards,
  title={Towards spotting and recognition of handwritten words in indic scripts},
  author={Dutta, Kartik and Krishnan, Praveen and Mathew, Minesh and Jawahar, CV},
  booktitle={2018 16th International Conference on Frontiers in Handwriting Recognition (ICFHR)},
  pages={32--37}, year={2018}, organization={IEEE}}
```

</details>
