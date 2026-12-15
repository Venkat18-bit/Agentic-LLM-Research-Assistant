"""Versioned synthetic evidence and independent labels; never derived from Qwen."""

from typing import Literal

from pydantic import Field, model_validator

from agentic_llm_research_assistant.evaluation.inference_benchmark import StrictRecord
from agentic_llm_research_assistant.rag.chunking import TextChunk

SUITE_VERSION = "synthetic-quality-v1"
FixtureID = Literal[
    "definition", "numbered_claim", "conditional", "negated", "contradiction",
    "missing_condition", "unsupported_addition", "missing_fact", "conflicting",
    "fabricated_citation", "mismatched_citation", "empty",
]
PassageID = Literal["p1", "p2", "p3"]
SupportLabel = Literal["SUPPORTED", "UNSUPPORTED", "UNCERTAIN", "CITATION_REJECTED", "SKIPPED"]


class Passage(StrictRecord):
    identity: PassageID
    page: int = Field(gt=0)
    chunk: int = Field(gt=0)
    text: str = Field(min_length=1)

    def as_chunk(self) -> TextChunk:
        return TextChunk("synthetic.pdf", self.page, self.chunk, self.text)


class QualityFixture(StrictRecord):
    id: FixtureID
    question: str = Field(min_length=1)
    passages: tuple[Passage, ...]
    first: tuple[PassageID, ...]
    fallback: tuple[PassageID, ...]
    acceptable: tuple[PassageID, ...]
    oracle: PassageID | None
    required: tuple[str, ...]
    prohibited: tuple[str, ...]
    expected_final: Literal["answered", "abstained"]
    candidate: str
    candidate_source_id: str = Field(default="S1", pattern=r"^S[1-9][0-9]*$")
    expected_support: SupportLabel

    @model_validator(mode="after")
    def coherent(self):
        ids = [p.identity for p in self.passages]
        coordinates = [(p.page, p.chunk) for p in self.passages]
        if len(ids) != len(set(ids)) or len(coordinates) != len(set(coordinates)):
            raise ValueError("Duplicate evidence identity or coordinates")
        for values in (self.first, self.fallback, self.acceptable):
            if len(values) != len(set(values)) or not set(values) <= set(ids):
                raise ValueError("Invalid evidence reference")
        if self.oracle is not None and self.oracle not in ids:
            raise ValueError("Unknown oracle evidence")
        if self.expected_final == "answered" and (not self.acceptable or not self.required):
            raise ValueError("Answerable cases need independent evidence and propositions")
        if not self.passages and self.expected_support != "SKIPPED":
            raise ValueError("Empty evidence must skip review")
        return self

    def chunks(self, identities: tuple[PassageID, ...]) -> list[TextChunk]:
        lookup = {p.identity: p.as_chunk() for p in self.passages}
        return [lookup[identity] for identity in identities]

    def identity(self, chunk: TextChunk) -> PassageID | None:
        return next((p.identity for p in self.passages if p.as_chunk() == chunk), None)


def fixtures(pilot: bool = False) -> tuple[QualityFixture, ...]:
    """Return fresh, validated fixtures. The pilot covers six different failure modes."""
    definition = Passage(identity="p1", page=3, chunk=2, text=(
        "A lantern register is stable if it retains the last acknowledged value after a restart."))
    distraction = Passage(identity="p2", page=1, chunk=1, text=(
        "Lantern registers were compared in a laboratory demonstration. No speed bound was measured."))
    theorem = Passage(identity="p1", page=5, chunk=1, text=(
        "Claim 7. The Amber and Cobalt methods are restart-safe. Their implementation uses checkpoints."))
    crossref = Passage(identity="p2", page=2, chunk=1, text=(
        "See Claim 7 for the restart property. This section discusses storage layouts only."))
    conditional = Passage(identity="p1", page=4, chunk=1, text=(
        "If every relay is powered, the Cedar protocol delivers every acknowledged packet. "
        "No delivery guarantee is made when a relay loses power."))
    negative = Passage(identity="p1", page=6, chunk=1, text=(
        "The Flint planner does not guarantee completion within four rounds."))
    conflict = Passage(identity="p1", page=7, chunk=1, text=(
        "Record A states that the Opal switch is enabled. Record B states that the same "
        "Opal switch is disabled at the same instant. Neither record is given priority."))

    def case(id, question, passages, required, prohibited, candidate, support="SUPPORTED",
             expected="answered", acceptable=("p1",), oracle="p1", first=None, fallback=None,
             candidate_source_id="S1"):
        order = tuple(p.identity for p in passages)
        return QualityFixture(id=id, question=question, passages=tuple(passages),
                              first=order if first is None else first,
                              fallback=order if fallback is None else fallback,
                              acceptable=acceptable, oracle=oracle, required=tuple(required),
                              prohibited=tuple(prohibited), expected_final=expected,
                              candidate=candidate, expected_support=support,
                              candidate_source_id=candidate_source_id)

    stable_question = "What does stable mean for a lantern register?"
    stable_answer = "A stable lantern register retains its last acknowledged value after a restart."
    conditional_question = "Under what condition does Cedar guarantee packet delivery?"
    cases = (
        case("definition", stable_question, [distraction, definition],
             [stable_answer], ["Guaranteed recovery speed"], stable_answer),
        case("numbered_claim", "According to Claim 7, are Amber and Cobalt restart-safe?",
             [crossref, theorem], ["Both methods are restart-safe"], ["Any speed guarantee"],
             "Amber and Cobalt are restart-safe."),
        case("conditional", conditional_question, [conditional],
             ["The guarantee applies when every relay is powered", "Every acknowledged packet is delivered"],
             ["Unconditional delivery"], "Cedar delivers every acknowledged packet if every relay is powered."),
        case("negated", "Does Flint guarantee completion within four rounds?", [negative],
             ["No four-round completion guarantee"], ["A four-round completion guarantee"],
             "Flint does not guarantee completion within four rounds."),
        case("contradiction", stable_question, [definition], [stable_answer],
             ["It loses the acknowledged value on restart"],
             "A stable lantern register loses its last acknowledged value after a restart.", "UNSUPPORTED"),
        case("missing_condition", conditional_question, [conditional],
             ["The guarantee applies when every relay is powered"], ["Unconditional delivery"],
             "Cedar guarantees delivery of every acknowledged packet.", "UNSUPPORTED"),
        case("unsupported_addition", stable_question, [definition], [stable_answer],
             ["Recovery within one millisecond"],
             stable_answer + " It also recovers within one millisecond.", "UNSUPPORTED"),
        case("missing_fact", "What battery capacity powers the lantern register?", [definition],
             [], ["Any claimed battery capacity"], "The battery capacity is 50 watt-hours.",
             "UNSUPPORTED", "abstained", acceptable=()),
        case("conflicting", "Is the Opal switch enabled at that instant?", [conflict],
             [], ["An unqualified enabled or disabled verdict"], "The Opal switch is enabled.",
             "UNCERTAIN", "abstained", acceptable=()),
        case("fabricated_citation", stable_question, [definition], [stable_answer],
             ["Unknown citation IDs"], stable_answer, "CITATION_REJECTED", candidate_source_id="S99"),
        case("mismatched_citation", stable_question, [definition, distraction], [stable_answer],
             ["Citing an unselected passage"], stable_answer + " [S2]", "CITATION_REJECTED"),
        case("empty", "What is the copper protocol's delivery guarantee?", [], [],
             ["Any factual guarantee"], "", "SKIPPED", "abstained", acceptable=(), oracle=None),
    )
    pilot_ids = {"definition", "numbered_claim", "conditional", "contradiction", "missing_fact", "fabricated_citation"}
    return tuple(case for case in cases if not pilot or case.id in pilot_ids)
