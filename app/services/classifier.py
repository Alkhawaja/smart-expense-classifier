from pathlib import Path
from typing import Dict

import joblib

from app.config import settings


class ExpenseClassifier:
    def __init__(self) -> None:
        self.model = None
        self.labels = None
        self._load_model()

    def _load_model(self) -> None:
        model_path = Path(settings.model_path)
        if not model_path.exists():
            self.model = None
            self.labels = None
            return

        payload = joblib.load(model_path)
        self.model = payload.get("model")
        self.labels = payload.get("labels")

    def predict(self, description: str, merchant: str) -> str:
        if not self.model or not self.labels:
            return "Untrained"

        text = f"{description} {merchant}".strip()
        prediction = self.model.predict([text])[0]
        return str(prediction)


def save_model(payload: Dict[str, object]) -> None:
    model_path = Path(settings.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, model_path)
