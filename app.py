"""Demo: type a Hindi word, choose a writer, get four handwritten versions.

  python app.py                       uses the files in release/
  python app.py --model user/name     uses a Hugging Face model repo
"""

import argparse
import os

import gradio as gr
from PIL import Image

from hhw.handwriter import Handwriter, check_word

COPIES = 4
ABOUT = """# Hindi handwriting generator
Type one Hindi word and pick one of 12 writers. The model draws it four times; change the seed for new versions.
Each label shows what a separate handwriting recogniser reads in the image.

Common words work best. Words of 8 or more aksharas, long hyphenated words and rare conjuncts often fail."""
CREDIT = """Trained on [IIIT-INDIC-HW-WORDS-Hindi](https://ilocr.iiit.ac.in/dataset/18/) (IIIT Hyderabad, CC BY 4.0).
The styles belong to real, anonymous writers. Don't use the images to pass something off as written by a person."""


def build(model):
    def draw(text, writer, seed):
        try:
            word = check_word(text)
        except ValueError as problem:
            raise gr.Error(str(problem), print_exception=False)
        images = model.draw([word] * COPIES, int(writer), seed=int(seed))
        read = model.read(images)
        shown = [gr.Image(Image.fromarray(x).resize((768, 192), Image.Resampling.BICUBIC),
                          label="Read correctly" if r == word else f"Read as: {r or '(nothing)'}")
                 for x, r in zip(images, read)]
        new = model.new_aksharas(word)
        note = f"**{word}**: {sum(r == word for r in read)} of {COPIES} read correctly."
        if new:
            note += f" Not in the training words, so mistakes are more likely: {', '.join(new)}"
        return note, *shown

    with gr.Blocks(title="Hindi handwriting generator") as demo:
        gr.Markdown(ABOUT)
        with gr.Row():
            text = gr.Textbox(label="Hindi word", value="नमस्ते", max_lines=1)
            writer = gr.Dropdown([(f"Writer {i}", i) for i in range(1, 13)], value=5, label="Writer")
            seed = gr.Number(label="Seed", value=0, precision=0, minimum=0, maximum=2**31)
        button = gr.Button("Write it", variant="primary")
        note = gr.Markdown()
        boxes = []
        for _ in range(COPIES // 2):
            with gr.Row():
                boxes += [gr.Image(label="Generated", format="png", interactive=False, height=170) for _ in range(2)]
        gr.Examples([["हिंदी", 1, 0], ["ज़िंदगी", 8, 0], ["विद्यालय", 10, 0], ["चाँद", 12, 0], ["प्रार्थना", 7, 0]], [text, writer, seed])
        gr.Markdown(CREDIT)
        button.click(draw, [text, writer, seed], [note, *boxes], api_name="draw")
        text.submit(draw, [text, writer, seed], [note, *boxes], api_name=False)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("HHW_MODEL", "release"))
    parser.add_argument("--device", help="cuda or cpu; default is cuda if there is one")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build(Handwriter.load(args.model, args.device)).queue(max_size=20).launch(server_port=args.port)
