"""Write the versioned API schema without loading production models or storage."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from vf.serve.app import create_app
from vf.serve.settings import Settings

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()

with TemporaryDirectory(prefix="vf-openapi-") as workdir:
    root = Path(workdir)
    settings = Settings(profile="demo", database_url=f"sqlite:///{root / 'contract.db'}",
                        storage_dir=str(root / "audio"), model_registry=str(root / "none.yaml"),
                        embedded_worker=True, demo_auto_migrate=True)
    args.output.write_text(json.dumps(create_app(settings).openapi(), indent=2) + "\n")
