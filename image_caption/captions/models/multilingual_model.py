"""Translates English captions with mBART."""
import threading

# Code used by the page: (name in the menu, language code of mBART)
LANGUAGES = {
    "en": ("English", "en_XX"),
    "hi": ("Hindi", "hi_IN"),
    "mr": ("Marathi", "mr_IN"),
    "es": ("Spanish", "es_XX"),
    "fr": ("French", "fr_XX"),
    "de": ("German", "de_DE"),
    "it": ("Italian", "it_IT"),
    "ja": ("Japanese", "ja_XX"),
    "ru": ("Russian", "ru_RU"),
}


class TranslationError(RuntimeError):
    """The translation cannot be used."""


def as_sentence(caption):
    """Capital letter and full stop. Without the full stop, mBART makes up unrelated Spanish text."""
    caption = caption.strip()
    if not caption:
        return caption
    caption = caption[0].upper() + caption[1:]
    return caption if caption[-1] in ".!?" else caption + "."


def looks_invented(caption, translation):
    """True if the translation is far longer than a translation of this caption can be."""
    return len(translation) > 2.2 * len(caption) + 10


class MultilingualTranslator:
    """Loads on the first translation and stays in memory."""

    def __init__(self, name="facebook/mbart-large-50-many-to-many-mmt"):
        self.name = name
        self._lock = threading.Lock()
        self._loaded = None

    def _load(self):
        with self._lock:
            if self._loaded is None:
                import torch
                from transformers import AutoTokenizer, MBartForConditionalGeneration

                device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if device == "cuda" else torch.float32
                tokenizer = AutoTokenizer.from_pretrained(self.name, src_lang="en_XX")
                model = MBartForConditionalGeneration.from_pretrained(self.name, dtype=dtype)
                self._loaded = tokenizer, model.to(device).eval()
            return self._loaded

    def _generate(self, sentences, mbart_code):
        import torch

        tokenizer, model = self._load()
        batch = tokenizer(sentences, return_tensors="pt", padding=True, truncation=True).to(model.device)
        with torch.inference_mode():
            generated_ids = model.generate(
                **batch,
                forced_bos_token_id=tokenizer.convert_tokens_to_ids(mbart_code),
                max_new_tokens=100,
                num_beams=4,
            )
        return tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

    def translate(self, sentences, language):
        """One translation for each sentence, in the same order."""
        if language == "en" or not sentences:
            return list(sentences)
        translations = self._generate(sentences, LANGUAGES[language][1])
        # mBART puts spaces around the Marathi sign that joins two consonants
        translations = [t.replace(" \u094d ", "\u094d").strip() for t in translations]
        for sentence, translation in zip(sentences, translations, strict=True):
            if not translation or looks_invented(sentence, translation):
                raise TranslationError(f"{language}: {sentence!r} became {translation!r}")
        return translations
