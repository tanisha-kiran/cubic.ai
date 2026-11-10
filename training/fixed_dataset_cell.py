"""
Drop-in replacement for the MultimodalDataset / collate_fn cell in
train-qlora-quick600.ipynb (Kaggle). Everything else in the notebook stays.

Bug in the original: `labels = input_ids.clone()` trains on the WHOLE
sequence -- system prompt, question and hundreds of <|image_pad|> tokens --
so most of the loss (and the "converging" curve) is the model learning to
predict the chat template, and the answer tokens get a tiny share of the
gradient. Here every label before the assistant's answer is -100 (ignored),
so the loss is computed on the answer only.

Second fix: labels were padded with 0 (a real token id). They are now padded
with -100, input_ids with the pad token, attention_mask with 0.

Suggested settings with this fix: train on multimodal_train_clean.jsonl
(~4k items) rather than the 600 subset, NUM_EPOCHS = 2, LEARNING_RATE = 1e-4.
5 epochs on 600 examples at 2e-4 tends to overfit and erode general
instruction following.
"""

import json
import os

import torch
from PIL import Image
from torch.utils.data import Dataset

IGNORE_INDEX = -100


class MultimodalDataset(Dataset):
    def __init__(self, jsonl_path, image_root, processor):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.records = [json.loads(line) for line in f]
        self.image_root = image_root
        self.processor = processor

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        image_path = record["image"]
        if not os.path.isabs(image_path):
            image_path = os.path.join(self.image_root, os.path.basename(image_path))
        image = Image.open(image_path).convert("RGB")

        question = record["conversations"][0]["value"].replace("<image>", "").strip()
        answer = record["conversations"][1]["value"]
        if isinstance(answer, list):
            answer = answer[0]

        user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        full = user + [{"role": "assistant", "content": [{"type": "text", "text": str(answer)}]}]

        prompt_text = self.processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
        full_text = self.processor.apply_chat_template(full, tokenize=False, add_generation_prompt=False)

        # Same image in both, so the image tokens expand identically and the
        # prompt is an exact prefix of the full sequence.
        prompt_len = self.processor(text=[prompt_text], images=[image], return_tensors="pt")["input_ids"].shape[1]
        inputs = self.processor(text=[full_text], images=[image], return_tensors="pt")

        labels = inputs["input_ids"].clone()
        labels[:, :prompt_len] = IGNORE_INDEX
        inputs["labels"] = labels
        return {k: v.squeeze(0) for k, v in inputs.items()}


def make_collate_fn(pad_token_id):
    pad_values = {"input_ids": pad_token_id, "labels": IGNORE_INDEX, "attention_mask": 0}

    def collate_fn(batch):
        out = {}
        for k in batch[0].keys():
            tensors = [item[k] for item in batch]
            if k in pad_values:
                out[k] = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=pad_values[k])
            elif k in ("pixel_values", "image_grid_thw"):
                out[k] = torch.cat(tensors, dim=0)  # Qwen2.5-VL flattens patches across the batch
            else:
                out[k] = torch.stack(tensors)
        return out

    return collate_fn


# In the notebook:
#   train_dataset = MultimodalDataset(TRAIN_JSONL, IMAGE_ROOT, processor)
#   eval_dataset  = MultimodalDataset(EVAL_JSONL, IMAGE_ROOT, processor)
#   collate_fn = make_collate_fn(processor.tokenizer.pad_token_id)
#
# Sanity check before training -- should print only the answer text:
#   s = train_dataset[0]
#   print(processor.tokenizer.decode(s["labels"][s["labels"] != IGNORE_INDEX]))
