import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")

LANG_MAP = {
    "Kikuyu": "kik_Latn",
    "Kiswahili": "swh_Latn",
    "English": "eng_Latn",
}

class ThiomiTranslator:
    def __init__(self, model_path=MODEL_DIR):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()

    def predict(self, text: str, source_lang: str = "English", target_lang: str = "Kikuyu") -> str:
        if not text or not text.strip():
            return ""

        src_code = LANG_MAP.get(source_lang, "eng_Latn")
        tgt_code = LANG_MAP.get(target_lang, "kik_Latn")

        self.tokenizer.src_lang = src_code
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)

        with torch.no_grad():
            generated_tokens = self.model.generate(
                **inputs,
                forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(tgt_code),
                max_length=128,
                num_beams=4,
            )

        return self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]

if __name__ == "__main__":
    translator = ThiomiTranslator()
    sample = input("Enter English text to translate into Gĩkũyũ: ")
    print("Gĩkũyũ Translation:", translator.predict(sample, "English", "Kikuyu"))