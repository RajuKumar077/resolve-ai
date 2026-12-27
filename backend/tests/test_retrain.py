from types import SimpleNamespace

import pandas as pd

from app.experiments import retrain


def test_export_training_set_copies_banking77_validation(tmp_path, monkeypatch):
    processed = tmp_path / "source" / "processed"
    processed.mkdir(parents=True)
    pd.DataFrame({"instruction": ["example"], "intent": ["track_order"]}).to_csv(
        processed / "bitext_train.csv", index=False
    )
    pd.DataFrame({"text": ["unrelated banking message"]}).to_csv(
        processed / "banking77_validation.csv", index=False
    )

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(retrain, "get_session_factory", lambda: lambda: Session())
    monkeypatch.setattr(retrain, "labelled_feedback", lambda _db: [])
    work_dir = tmp_path / "candidate"

    count = retrain.export_training_set(work_dir, SimpleNamespace(data_dir=tmp_path / "source"))

    assert count == 0
    copied = work_dir / "data" / "processed" / "banking77_validation.csv"
    assert pd.read_csv(copied)["text"].tolist() == ["unrelated banking message"]
