"""Package local trained model and RAG knowledge files for the OCI VM deploy.

The resulting archive is intentionally ignored by Git. Upload it to the VM over
SSH; do not commit the model artifacts or processed dataset to the repository.
"""

import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS = (
    "backend/app/models/saved/eval_report.json",
    "backend/app/models/saved/hybrid_centroids.npy",
    "backend/app/models/saved/hybrid_classifier.joblib",
    "backend/app/models/saved/hybrid_metadata.json",
    "backend/app/models/saved/hybrid_tfidf.joblib",
    "data/processed/bitext_knowledge.csv",
)
OUTPUT = ROOT / ".deploy-assets" / "resolveai-assets.tar.gz"


def main() -> None:
    missing = [path for path in ASSETS if not (ROOT / path).is_file()]
    if missing:
        raise SystemExit("Missing local deployment assets:\n" + "\n".join(missing))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(OUTPUT, "w:gz") as archive:
        for path in ASSETS:
            archive.add(ROOT / path, arcname=path, recursive=False)

    print(f"Created {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size:,} bytes)")
    print(f"Packaged {len(ASSETS)} model and knowledge files; none were added to Git.")


if __name__ == "__main__":
    main()
