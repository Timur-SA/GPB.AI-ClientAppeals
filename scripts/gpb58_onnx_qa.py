"""Local quantized extractive QA for the answerability experiment."""

from pathlib import Path

import numpy as np


class OnnxQA:
    def __init__(self, path: Path) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if tokenizer is None or not tokenizer.is_fast:
            raise ValueError("Extractive QA requires a fast tokenizer")
        self.tokenizer = tokenizer
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.inputs = [item.name for item in self.session.get_inputs()]

    def extract(self, question: str, context: str) -> tuple[float, str]:
        tokens = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=384,
            stride=96,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="np",
        )
        offsets = tokens["offset_mapping"]
        inputs = {
            name: np.asarray(tokens[name], dtype=np.int64)
            if name in tokens
            else np.zeros_like(tokens["input_ids"], dtype=np.int64)
            for name in self.inputs
        }
        starts, ends = self.session.run(["start_logits", "end_logits"], inputs)
        if not isinstance(starts, np.ndarray) or not isinstance(ends, np.ndarray):
            raise ValueError("QA model must return dense logit arrays")
        best = (float("-inf"), "")
        for i, ids in enumerate(tokens["input_ids"]):
            cls = list(ids).index(self.tokenizer.cls_token_id)
            null_score = float(starts[i, cls] + ends[i, cls])
            mask = np.array([part == 1 for part in tokens.sequence_ids(i)])
            positions = np.arange(len(ids))
            distance = positions[None, :] - positions[:, None]
            allowed = mask[:, None] & mask[None, :] & (distance >= 0) & (distance < 48)
            scores = np.where(allowed, starts[i, :, None] + ends[i, None, :] - null_score, -np.inf)
            start, end = np.unravel_index(scores.argmax(), scores.shape)
            score = float(scores[start, end])
            if score > best[0]:
                excerpt = context[int(offsets[i, start, 0]) : int(offsets[i, end, 1])]
                best = (score, excerpt)
        return best
