from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

LABEL_NAMES = {0: "Negative", 1: "Positive", 2: "Neutral"}

class BERTPairClassifier(nn.Module):
    def __init__(self, bert_model, num_classes=3, dropout_rate=0.1):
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


class BaseHotelBERTModel:
    def __init__(self, checkpoint_dir, model_subdir, max_length=256):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length

        checkpoint_dir = Path(checkpoint_dir)
        save_dir = checkpoint_dir / model_subdir

        self.tokenizer = AutoTokenizer.from_pretrained(save_dir)
        bert = AutoModel.from_pretrained(save_dir)

        self.model = BERTPairClassifier(bert_model=bert, num_classes=3, dropout_rate=0.1)
        self.model.classifier.load_state_dict(
            torch.load(checkpoint_dir / "classifier.pt", map_location=self.device)
        )
        self.model.to(self.device)
        self.model.eval()

    def predict(self, review: str, aspect: str) -> dict:
        review = review.strip()
        aspect = aspect.strip()

        encoding = self.tokenizer(
            review,
            aspect if aspect else None,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_token_type_ids=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            logits = self.model(
                input_ids=encoding["input_ids"].to(self.device),
                attention_mask=encoding["attention_mask"].to(self.device),
                token_type_ids=encoding["token_type_ids"].to(self.device),
            )
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        pred_idx = int(probs.argmax())
        return {
            "polarity": LABEL_NAMES[pred_idx],
            "confidence": float(probs[pred_idx]) * 100.0,
            "probabilities": {
                "Negative": float(probs[0]) * 100.0,
                "Positive": float(probs[1]) * 100.0,
                "Neutral": float(probs[2]) * 100.0,
            },
        }


class HotelOGModel(BaseHotelBERTModel):
    def __init__(self, checkpoint_dir="../Simple/absa_hotels/checkpoints_og_bert", max_length=256):
        super().__init__(
            checkpoint_dir=checkpoint_dir,
            model_subdir="fine_tuned_arabic_bert",
            max_length=max_length,
        )


class HotelRDropModel(BaseHotelBERTModel):
    def __init__(self, checkpoint_dir="../Simple/absa_hotels/checkpoints_rdrop", max_length=256):
        super().__init__(
            checkpoint_dir=checkpoint_dir,
            model_subdir="fine_tuned_arabic_bert_rdrop",
            max_length=max_length,
        )
