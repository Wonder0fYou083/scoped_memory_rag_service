import hashlib
import json

import pytest

from scoped_memory.retrieval.router import OnnxQueryRouter


def test_onnx_router_rejects_model_that_does_not_match_manifest(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"not-an-onnx-model")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "model_name": "test-router",
                "sha256": hashlib.sha256(b"different-content").hexdigest(),
                "labels": [{"kind": "slot", "value": "preferred_role"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="checksum"):
        OnnxQueryRouter(tmp_path)
