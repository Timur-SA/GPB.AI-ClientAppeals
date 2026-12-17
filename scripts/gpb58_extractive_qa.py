"""Experimental extractive QA on local model weights (Transformers 5)."""

from pathlib import Path


class ExtractiveQA:
    def __init__(self, path: Path) -> None:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.torch = torch
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if tokenizer is None or not tokenizer.is_fast:
            raise ValueError("Extractive QA requires a fast tokenizer with offsets")
        self.tokenizer = tokenizer
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        ).eval()

    def extract(self, question: str, context: str) -> tuple[float, str]:
        torch = self.torch
        tokens = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=384,
            stride=96,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        offsets = tokens.pop("offset_mapping")
        tokens.pop("overflow_to_sample_mapping")
        with torch.inference_mode():
            output = self.model(**tokens)
        best = (float("-inf"), "")
        for i, ids in enumerate(tokens["input_ids"]):
            cls = ids.tolist().index(self.tokenizer.cls_token_id)
            starts, ends = output.start_logits[i], output.end_logits[i]
            null_score = starts[cls] + ends[cls]
            mask = torch.tensor([part == 1 for part in tokens.sequence_ids(i)])
            positions = torch.arange(len(ids))
            distance = positions[None, :] - positions[:, None]
            allowed = mask[:, None] & mask[None, :] & (distance >= 0) & (distance < 48)
            scores = (starts[:, None] + ends[None, :] - null_score).masked_fill(
                ~allowed, -torch.inf
            )
            flat = int(scores.argmax())
            start, end = divmod(flat, len(ids))
            score = float(scores[start, end])
            if score > best[0]:
                excerpt = context[int(offsets[i, start, 0]) : int(offsets[i, end, 1])]
                best = (score, excerpt)
        return best
