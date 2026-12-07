"""Run the symbolic NEUMANN temporal safety example on CPU."""

from numbers import Real
from pathlib import Path

import torch

from logic_utils import get_lang, true
from message_passing import MessagePassingModule
from neumann import NEUMANN
from reasoning_graph import ReasoningGraphModule
from soft_logic import SoftLogic


def build_temporal_reasoner(device="cpu"):
    """Load the temporal safety language and build its fixed reasoning graph."""
    project = Path(__file__).resolve().parents[1]
    device = torch.device(device)
    lang, clauses, background, background_clauses, terms, atoms = get_lang(
        project / "src/lark/exp.lark",
        str(project / "data/lang") + "/",
        "temporal",
        "safety",
        term_depth=0,
    )
    graph = ReasoningGraphModule(
        clauses + background_clauses,
        atoms,
        terms,
        lang,
        device,
        max_term_depth=0,
        grounding_jobs=1,
    )
    # Three reasoning rounds cover approaching, unsafe_approach and unsafe.
    message_passing = MessagePassingModule(SoftLogic(), device, T=3)
    reasoner = NEUMANN(
        clauses,
        atoms,
        message_passing,
        graph,
        program_size=len(clauses),
        device=device,
        bk_clauses=background_clauses,
    )
    return reasoner, background


def make_initial_valuations(atoms, background, observations, *, device="cpu"):
    """Build fresh valuations from a batch of ground-atom names and scores."""
    observations = list(observations)
    if not observations:
        raise ValueError("Provide at least one set of observations")

    indices = {str(atom): i for i, atom in enumerate(atoms)}
    fixed_indices = {indices[str(atom)] for atom in background}
    fixed_indices.add(indices[str(true)])
    values = torch.zeros((len(observations), len(atoms)), device=device, dtype=torch.float32)
    values[:, sorted(fixed_indices)] = 1.0
    for row, facts in enumerate(observations):
        for name, score in facts.items():
            if name not in indices:
                raise ValueError(f"Unknown ground atom {name}")
            index = indices[name]
            source = atoms[index].pred.valuation_source
            if index in fixed_indices or source in ("clock", "knowledge", "reasoning"):
                raise ValueError(f"{name} is not an observation")
            if not isinstance(score, Real) or not 0 <= score <= 1:
                raise ValueError(f"{name} requires a score between 0 and 1")
            values[row, index] = score
    return values


def demo_observations():
    """Create two histories with the same observations at the final time slot."""
    shared = {
        "near(robot0,human0,now)": 0.95,
        "fast(robot0,now)": 0.9,
        "visible(human0,past2)": 1.0,
        "tracked(robot0,past2,past1)": 1.0,
        "tracked(human0,past2,past1)": 1.0,
        "tracked(robot0,past1,now)": 1.0,
        "tracked(human0,past1,now)": 1.0,
    }
    return [
        {
            **shared,
            "distance_decreasing(robot0,human0,past2,past1)": 0.95,
            "distance_decreasing(robot0,human0,past1,now)": 0.95,
        },
        {
            **shared,
            "distance_increasing(robot0,human0,past2,past1)": 0.95,
            "distance_increasing(robot0,human0,past1,now)": 0.95,
        },
    ]


def main():
    reasoner, background = build_temporal_reasoner()
    initial = make_initial_valuations(reasoner.atoms, background, demo_observations())
    with torch.no_grad():
        result = reasoner(initial)

    print(f"{'Ground atom':45} {'Approaching':>12} {'Moving away':>12}")
    for query in (
        "before(past2,now)",
        "previously_seen(human0,now)",
        "approaching(robot0,human0,past1,now)",
        "moving_away(robot0,human0,past1,now)",
        "unsafe(robot0,now)",
    ):
        approach, away = reasoner.predict_by_atom(result, query)
        print(f"{query:45} {approach.item():12.3f} {away.item():12.3f}")


if __name__ == "__main__":
    main()
