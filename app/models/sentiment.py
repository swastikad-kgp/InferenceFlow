import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from app.models.base import BaseModel


class SentimentModel(BaseModel):

    def __init__(self):
        self.model_name="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer=None
        self.model=None

    def load(self)->None:
        self.tokenizer=AutoTokenizer.from_pretrained(self.model_name)
        self.model=AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

    def predict(self,text:str)->tuple[str,float]:
        if self.model is None:
            raise RuntimeError("Model is not loaded")

        inputs=self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        inputs={k:v.to(self.device) for k,v in inputs.items()}

        with torch.inference_mode():
            outputs=self.model(**inputs)
            probabilities=torch.softmax(outputs.logits,dim=-1)

        confidence,index=torch.max(probabilities,dim=-1)

        label=self.model.config.id2label[index.item()]

        return label,confidence.item()

    def predict_batch(
        self, texts: list[str]
    ) -> list[tuple[str, float]]:

        if not texts:
            return []

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded")

        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model(**inputs)

            probabilities = torch.softmax(
                outputs.logits, dim=-1
            )

            scores, indices = torch.max(
                probabilities, dim=-1
            )

        results = []

        for index, score in zip(
            indices.tolist(), scores.tolist()
        ):
            label = self.model.config.id2label[index]
            results.append((label, score))

        return results

    def unload(self)->None:
        self.model=None
        self.tokenizer=None

        if self.device.type=="cuda":
            torch.cuda.empty_cache()