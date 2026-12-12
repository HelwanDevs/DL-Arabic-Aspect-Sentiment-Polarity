from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class BERTPairClassifier(nn.Module):
    def __init__(self, bert_model, num_classes=2, dropout_rate=0.1):
        super().__init__()
        self.bert = bert_model
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(bert_model.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_embedding = self.dropout(outputs.last_hidden_state[:, 0, :])
        return self.classifier(cls_embedding)


class AdvancedModel:
    LABELS = {0: "Negative", 1: "Positive"}

    def __init__(self, checkpoint_dir: str = "../Simple/models/absa_checkpoints"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint_path = Path(checkpoint_dir)
        save_dir = checkpoint_path / "fine_tuned_arabic_bert"

        self.tokenizer = AutoTokenizer.from_pretrained(save_dir)
        bert = AutoModel.from_pretrained(save_dir)

        self.model = BERTPairClassifier(bert_model=bert, num_classes=2)
        self.model.classifier.load_state_dict(
            torch.load(checkpoint_path / "classifier.pt", map_location=self.device)
        )
        self.model.to(self.device)
        self.model.eval()

    def predict(self, review: str, aspect: str = "") -> dict:
        review = review.strip()
        aspect = aspect.strip()

        inputs = self.tokenizer(
            review,
            aspect if aspect else None,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
            return_token_type_ids=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                token_type_ids=inputs["token_type_ids"],
            )
            proba = torch.softmax(logits, dim=1)[0].cpu().numpy()

        pred_idx = int(np.argmax(proba))
        return {
            "polarity": self.LABELS[pred_idx],
            "confidence": round(float(proba[pred_idx]) * 100, 2),
            "probabilities": {
                "Negative": round(float(proba[0]) * 100, 2),
                "Positive": round(float(proba[1]) * 100, 2),
            },
        }