"""Writes an English caption for an image."""
import threading


class CaptionModel:
    """A pretrained BLIP or BLIP-2 model. It loads on the first caption and stays in memory."""

    def __init__(self, name):
        self.name = name
        self._lock = threading.Lock()
        self._loaded = None

    def _load(self):
        with self._lock:
            if self._loaded is None:
                # Imported here, because PyTorch takes seconds to import and most commands do not need it
                import torch
                from transformers import AutoModelForImageTextToText, AutoProcessor

                device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if device == "cuda" else torch.float32
                processor = AutoProcessor.from_pretrained(self.name)
                model = AutoModelForImageTextToText.from_pretrained(self.name, dtype=dtype)
                self._loaded = processor, model.to(device).eval()
            return self._loaded

    def caption(self, image):
        import torch

        processor, model = self._load()
        inputs = processor(images=image, return_tensors="pt").to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=50,
                num_beams=5,
                no_repeat_ngram_size=2,
                early_stopping=True,
            )
        return processor.decode(generated_ids[0], skip_special_tokens=True).strip()
