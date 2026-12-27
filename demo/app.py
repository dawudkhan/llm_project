import argparse
from threading import Thread

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

STOP_IDS = [151645, 151643]
EXAMPLES = [
    "پاکستان کے شمالی علاقوں کے بارے میں مختصر بتائیں۔",
    "Explain photosynthesis in two sentences.",
    "Translate into Urdu: Education is the key to success.",
    "اس جملے کا انگریزی میں ترجمہ کریں: آج موسم بہت خوشگوار ہے۔",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/sft-cpt100-v2/final")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()

    def text_of(content):
        if isinstance(content, list):
            return "".join(part.get("text", "") for part in content if isinstance(part, dict))
        return content

    def respond(message, history, temperature, max_new_tokens):
        messages = [{"role": h["role"], "content": text_of(h["content"])} for h in history]
        messages.append({"role": "user", "content": message})
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(args.device)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature or None,
            repetition_penalty=1.1,
            eos_token_id=STOP_IDS,
        )
        errors = []

        def generate():
            try:
                model.generate(**kwargs)
            except Exception as e:
                errors.append(e)
                streamer.end()

        Thread(target=generate).start()
        text = ""
        for piece in streamer:
            text += piece
            yield text
        if errors:
            yield text + f"\n\n[generation failed: {errors[0]}]"

    gr.ChatInterface(
        respond,
        title="urdu-english qwen2.5-0.5b",
        examples=[[e, 0.0, 256] for e in EXAMPLES],
        additional_inputs=[
            gr.Slider(0.0, 1.2, value=0.0, step=0.1, label="temperature"),
            gr.Slider(32, 1024, value=256, step=32, label="max new tokens"),
        ],
    ).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
