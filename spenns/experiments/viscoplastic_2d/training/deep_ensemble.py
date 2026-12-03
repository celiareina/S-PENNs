"""Float32 GPU derivative fitting with full-data SOAP updates and held-out checks."""

from dataclasses import asdict

from ..config import (
    SCHEMA,
    STATE_CONVENTION,
    enforce_gpu0_only_environment,
)

enforce_gpu0_only_environment()

from spenns.uq.artifacts import checksum, write_json
from .backbone import train_base


def train_ensemble(arrays, metadata, prepared, directory, config):
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(directory)
    directory.mkdir(parents=True, exist_ok=True)
    record = dict(schema=SCHEMA, state_convention=STATE_CONVENTION, status="running", kind="ensemble", method="deep_ensemble", members=[],
                  training=asdict(config), reference_config=metadata["reference_config"], scales=metadata["scales"],
                  mesh=metadata["mesh"], source=metadata["source"], source_sha256=metadata["source_sha256"])
    write_json(directory/"manifest.json", record)
    try:
        for member in range(config.ensemble_members):
            path = directory/f"member_{member:02d}"
            train_base(arrays, metadata, prepared, path, config, member=member)
            record["members"].append(dict(directory=path.name, sha256=checksum(path/"model.msgpack")))
            write_json(directory/"manifest.json", record)
        record["status"] = "complete"
        write_json(directory/"manifest.json", record)
    except Exception as error:
        record.update(status="failed", error=str(error))
        write_json(directory/"manifest.json", record)
        raise
