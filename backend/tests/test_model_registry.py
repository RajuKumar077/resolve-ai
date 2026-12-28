from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Base, ModelVersion
from app.db.session import get_db
from app.main import app


def _use_database(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'registry.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    def override_db():
        with factory() as db:
            yield db

    app.dependency_overrides[get_db] = override_db
    return engine, factory


def test_model_registry_lists_versions_and_marks_production_active(client, tmp_path):
    engine, factory = _use_database(tmp_path)
    with factory() as db:
        db.add_all(
            [
                ModelVersion(version="v-candidate", stage="candidate", metrics={"accuracy": 0.98}, artifact_path="private/path"),
                ModelVersion(version="v-production", stage="production", metrics={"accuracy": 0.99}, artifact_path="private/path"),
            ]
        )
        db.commit()

    try:
        response = client.get("/api/v1/admin/models")
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()

    assert response.status_code == 200
    payload = response.json()
    assert payload["active_version"] == "v-production"
    assert payload["active_stage"] == "production"
    assert payload["model_name"] == "stub"
    assert {row["version"] for row in payload["versions"]} == {"v-candidate", "v-production"}
    assert next(row for row in payload["versions"] if row["active"])["version"] == "v-production"
    assert "artifact_path" not in payload["versions"][0]


def test_model_registry_falls_back_to_loaded_model_when_empty(client, tmp_path):
    engine, _factory = _use_database(tmp_path)

    try:
        response = client.get("/api/v1/admin/models")
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()

    assert response.status_code == 200
    assert response.json() == {
        "active_version": "stub",
        "active_stage": "loaded",
        "model_name": "stub",
        "versions": [],
    }
