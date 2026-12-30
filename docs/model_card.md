---
license: cc-by-4.0
language: hi
tags: [handwriting-generation, devanagari, hindi, flow-matching]
---

# Hindi handwriting generator

Draws a single Hindi word as a 64x256 grayscale image in the style of one of 12 writers.

**[Try it in your browser](https://huggingface.co/spaces/AdityaRajArora/hindi-handwriting-generator)**

![One generated word in all 12 writer styles](images/writers.png)

## Files

| File | What it is |
|---|---|
| `generator.safetensors` | U-Net, 47M weights (averaged weights after 60,000 steps) |
| `recogniser.safetensors` | CRNN with CTC, 6.4M weights, trained on real images only; it judges the output |
| `config.json` | Settings, exact versions of the VAE and CANINE to download, and the aksharas seen in training |

## Use

Needs the `hhw` package from the [code repository](https://github.com/aditya-raj-arora/hindi-handwriting-generator), which also has the demo and the training code.

```python
from hhw.handwriter import Handwriter
writer = Handwriter.load("AdityaRajArora/hindi-handwriting-generator")
images = writer.draw(["नमस्ते"], writer=5, seed=0)   # uint8 array, (1, 64, 256)
```

**Meant for** demos, learning, and experiments with extra training data for Hindi handwriting recognition. Whether it helps recognition has not been tested.

**Not meant for** passing text off as written by a person, or any forgery. The 12 styles come from real, anonymous people who wrote for the dataset.

## Training

74,923 images of 7,503 word groups by 12 writers. Flow matching on Stable Diffusion VAE latents, 60,000 steps, batch size 128, seed 0, about 4 hours on a laptop RTX 5070 Ti. Text goes in as frozen CANINE features. Sampling uses 30 steps of Heun's method with guidance 3.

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

## Samples

Real on the left of each pair, generated on the right. Random test words:

![Random test words](images/random.png)

Random misread words:

![Random misread words](images/misread.png)

## Limitations

- **Single words only**, in a 64x256 grayscale image. No sentences.
- **Only the 12 writers in the dataset.** It can't imitate anyone else's handwriting. Writers 9 and 11 are imitated less well (about 80% recognised).
- **Very long words often fail.** Two test words had 8 or more aksharas, and no generated copy of either was read correctly. Words of 6 or 7 aksharas are fine if all their aksharas occur in training, but 70% are misread if one doesn't (30 images).
- **Rare conjuncts** can lose or merge parts. Chandrabindu is weak too: 36% of those aksharas are misread, though real ones are nearly as bad (38%).
- The score depends on one recogniser. Tests showed that it overlooks 7 to 9% of missing dots. In a check by eye of 96 generated images that it had read correctly, no dot was missing.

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
