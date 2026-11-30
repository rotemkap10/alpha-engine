"""Interface for a later SEC section-change producer."""
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

Section = Literal["md_and_a","risk_factors"]


@dataclass(frozen=True)
class SectionEvidence:
    issuer_cik: int
    accession: str
    form: str
    section: Section
    document_url: str
    payload_sha256: str
    first_observed_at: datetime
    sec_acceptance_at: datetime | None
    availability_basis: str
    original_fragment_pointers: tuple[str,...]
    normalized_blocks: tuple[str,...]
    normalization_version: str


@dataclass(frozen=True)
class SectionChange:
    earlier: SectionEvidence
    later: SectionEvidence
    method_version: str
    # Ordered operations against earlier and later block spans. A missing section
    # is reported by the extractor and never treated as an empty section.
    edits: tuple[tuple[str,int,int,int,int],...]


class SectionDiffer(Protocol):
    def compare(self, earlier: SectionEvidence, later: SectionEvidence, *, cutoff: datetime) -> SectionChange:
        """Compare a matched section pair whose evidence was observed before cutoff."""
