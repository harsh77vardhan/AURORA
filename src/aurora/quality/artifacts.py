"""Local experimental checkpoint provenance and independent approval records."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


@dataclass(frozen=True)
class ResearchApproval:
    artifact_sha256: str
    model_version: str
    review_reference: str

    def authorizes_digest(self, digest):
        return (
            is_digest(self.artifact_sha256) and is_digest(digest)
            and self.artifact_sha256.lower() == digest.lower()
            and isinstance(self.review_reference, str) and bool(self.review_reference.strip())
            and isinstance(self.model_version, str) and bool(self.model_version.strip())
        )

    def matches(self, digest, provenance):
        return self.authorizes_digest(digest) and self.model_version == provenance.get("model_version")


def require_approved_pin(expected_sha256, approval, allow_synthetic):
    if allow_synthetic is True:
        return
    if type(approval) is not ResearchApproval or not approval.authorizes_digest(expected_sha256):
        raise ValueError("A trusted research approval is required before checkpoint loading")


def provenance_for(architecture, preprocessing, data_kind, supplied=None):
    metadata = {} if supplied is None else dict(supplied)
    if data_kind == "synthetic":
        metadata.setdefault("experiment_id", "synthetic-smoke")
        metadata.setdefault("model_version", "synthetic-v1")
        metadata.setdefault("dataset_manifest_sha256", None)
        metadata.setdefault("evaluation_evidence", {"scope": "synthetic_only"})
    metadata["architecture"] = architecture
    metadata["preprocessing_sha256"] = fingerprint(preprocessing)
    validate_provenance(metadata, architecture, preprocessing, data_kind)
    return metadata


def validate_provenance(metadata, architecture, preprocessing, data_kind):
    if not isinstance(metadata, dict) or data_kind not in {"synthetic", "reviewed_research"}:
        raise ValueError("Invalid artifact provenance")
    if metadata.get("architecture") != architecture or metadata.get("preprocessing_sha256") != fingerprint(preprocessing):
        raise ValueError("Artifact architecture or preprocessing does not match its provenance")
    if any(not isinstance(metadata.get(key), str) or not metadata[key].strip()
           for key in ("experiment_id", "model_version")):
        raise ValueError("Experiment identifier and model version are required")
    evidence = metadata.get("evaluation_evidence")
    if not isinstance(evidence, dict) or not evidence:
        raise ValueError("Evaluation evidence is required")
    if data_kind == "reviewed_research" and (
        not is_digest(metadata.get("dataset_manifest_sha256"))
        or evidence.get("scope") != "authentic_grouped_validation"
        or type(evidence.get("samples")) is not int or evidence["samples"] < 1
    ):
        raise ValueError("Reviewed research artifacts require a manifest and grouped evaluation evidence")
    fingerprint(metadata)


def require_use_approval(data_kind, digest, metadata, approval, allow_synthetic):
    if data_kind == "synthetic" and allow_synthetic is True:
        return
    if (
        data_kind == "reviewed_research" and type(approval) is ResearchApproval
        and approval.matches(digest, metadata)
    ):
        return
    raise ValueError("Checkpoint has no independent approval for this research use")


def verified_tensor_payload(path, expected_sha256, *, max_bytes=32 * 1024 * 1024):
    if not is_digest(expected_sha256):
        raise ValueError("A pinned SHA-256 is required")
    with Path(path).open("rb") as file:
        payload = file.read(max_bytes + 1)
    digest = sha256(payload).hexdigest()
    if len(payload) > max_bytes or digest != expected_sha256.lower():
        raise ValueError("Checkpoint size or checksum failed verification")
    record = torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
    if type(record) is not dict:
        raise ValueError("Expected a model-only checkpoint dictionary")
    return record, digest


def save_tensor_payload(path, record):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(record, temporary)
        digest = sha256(temporary.read_bytes()).hexdigest()
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return digest


def load_exact_tensors(model, state):
    expected = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("Unexpected model tensor keys")
    for name, reference in expected.items():
        value = state[name]
        if (
            type(value) is not torch.Tensor or value.shape != reference.shape
            or value.dtype != reference.dtype or value.layout != torch.strided
            or not value.isfinite().all()
        ):
            raise ValueError(f"Invalid model tensor {name}")
    model.load_state_dict(state, strict=True)
    return model.eval()


def artifact_summary(digest, metadata, approval, data_kind):
    approved = type(approval) is ResearchApproval and approval.matches(digest, metadata)
    return {
        "sha256": digest,
        "architecture": metadata["architecture"],
        "model_version": metadata["model_version"],
        "experiment_id": metadata["experiment_id"],
        "data_kind": data_kind,
        "verification": "research_approved" if approved else "integrity_verified",
        "approval_reference": approval.review_reference if approved else None,
    }
