import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.multilingual.language_detector import LanguageDetector


class ArticleTranslator:
    """Translate news articles using NLLB-200."""

    def __init__(self):
        self.detector = LanguageDetector()

        self.model_name = "facebook/nllb-200-distilled-600M"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = None
        self.model = None

        # Map langdetect codes to NLLB language codes
        self.language_codes = {
            "en": "eng_Latn",
            "th": "tha_Thai",
            "vi": "vie_Latn",
            "es": "spa_Latn",
            "fr": "fra_Latn",
            "de": "deu_Latn",
            "zh-cn": "zho_Hans",
            "zh-tw": "zho_Hant",
            "ja": "jpn_Jpan",
            "ko": "kor_Hang",
            "ar": "arb_Arab",
            "ru": "rus_Cyrl",
            "hi": "hin_Deva",
            "pt": "por_Latn",
            "it": "ita_Latn",
            "id": "ind_Latn"
        }

    def load_model(self):
        """Load the translation model when needed."""

        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name
            )

            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name
            ).to(self.device)

            self.model.eval()

    def translate_text(self, text, target_language="en"):
        """Detect and translate an article."""

        detection = self.detector.detect_language(text)
        source_language = detection["language"]

        if source_language == "unknown":
            raise ValueError("Unable to detect source language.")

        if detection["low_confidence"]:
            raise ValueError("Language detection confidence is too low.")

        # Skip translation when unnecessary
        if source_language == target_language:
            translated_text = text

        else:
            if source_language not in self.language_codes:
                raise ValueError(
                    f"Unsupported source language: {source_language}"
                )

            if target_language not in self.language_codes:
                raise ValueError(
                    f"Unsupported target language: {target_language}"
                )

            self.load_model()

            self.tokenizer.src_lang = self.language_codes[source_language]

            inputs = self.tokenizer(
                text,
                return_tensors="pt"
            ).to(self.device)

            if inputs["input_ids"].shape[1] > 512:
                raise ValueError(
                    "Article is too long. Please provide a shorter excerpt."
                )

            target_token = self.tokenizer.convert_tokens_to_ids(
                self.language_codes[target_language]
            )

            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    forced_bos_token_id=target_token,
                    max_new_tokens=512
                )

            translated_text = self.tokenizer.decode(
                outputs[0],
                skip_special_tokens=True
            )

        return {
            "source_language": source_language,
            "target_language": target_language,
            "original_text": text,
            "translated_text": translated_text,
            "detection_confidence": detection["confidence"],
            "translation_required": source_language != target_language
        }
