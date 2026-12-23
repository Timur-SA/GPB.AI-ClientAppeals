import csv
from dataclasses import dataclass
from pathlib import Path

from pipeline.DataModels import ClientSegment, CRMClientContext

PROFILE_COLUMNS = frozenset(
    {"request_id", "client_id", "client_segment", "active_products", "tenure_months"}
)


@dataclass(frozen=True)
class BatchProfiles:
    entries: dict[tuple[str, str], CRMClientContext]

    @classmethod
    def load(cls, path: Path) -> BatchProfiles:
        entries: dict[tuple[str, str], CRMClientContext] = {}
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not PROFILE_COLUMNS.issubset(reader.fieldnames or ()):
                raise ValueError("Trusted profile CSV lacks required columns")
            for row in reader:
                try:
                    request_id = row["request_id"].strip()
                    client_id = row["client_id"].strip()
                    segment = ClientSegment(row["client_segment"].strip().lower())
                    tenure = int(row["tenure_months"])
                    products = [
                        part.strip() for part in row["active_products"].split(";") if part.strip()
                    ]
                    key = (request_id, client_id)
                    if not request_id or not client_id or tenure < 0 or key in entries:
                        raise ValueError("Invalid or duplicate profile")
                except (AttributeError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid trusted profile CSV row {reader.line_num}"
                    ) from error
                entries[key] = CRMClientContext(
                    client_id=client_id,
                    client_segment=segment,
                    active_products=products,
                    tenure_months=tenure,
                )
        return cls(entries)

    def get(self, request_id: str, client_id: str) -> CRMClientContext | None:
        return self.entries.get((request_id, client_id))
