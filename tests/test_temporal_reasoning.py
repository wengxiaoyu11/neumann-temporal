import io
from pathlib import Path
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

import torch
from lark.exceptions import VisitError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fol.data_utils import DataUtils
from logic_utils import get_lang
from message_passing import MessagePassingModule
from neumann import NEUMANN
from reasoning_graph import ReasoningGraphModule
from run_temporal import build_temporal_reasoner, demo_observations, make_initial_valuations
from soft_logic import SoftLogic


GRAMMAR = ROOT / "src/lark/exp.lark"
LANGUAGES = str(ROOT / "data/lang") + "/"
RISK = "unsafe(robot0,now)"
DECREASING = "distance_decreasing(robot0,human0,past1,now)"


class TemporalReasoningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cls.reasoner, cls.background = build_temporal_reasoner()
        cls.lang = cls.reasoner.rgm.lang
        cls.parser = DataUtils(GRAMMAR, LANGUAGES, "temporal", "safety")

    def make_initial(self, observations):
        return make_initial_valuations(self.reasoner.atoms, self.background, observations)

    def test_atom_time_arguments_and_metadata(self):
        now = self.parser.parse_atom("near(robot0,human0,now)", self.lang)
        past = self.parser.parse_atom("near(robot0,human0,past1).", self.lang)
        approach = self.parser.parse_atom("approaching(robot0,human0,past1,now)", self.lang)
        self.assertNotEqual(now, past)
        self.assertTrue(now.is_neural)
        self.assertTrue(now.is_temporal)
        self.assertEqual(now.pred.semantic_category, "spatial_relation")
        self.assertEqual([term.dtype.name for term in approach.time_terms], ["time", "time"])
        self.assertEqual(str(approach.get_term_by_role("end_time")), "now")
        self.assertEqual([role for role, _ in approach.get_role_bindings()],
                         ["moving_entity", "reference_entity", "start_time", "end_time"])
        self.assertIn(approach, self.reasoner.atoms)

    def test_parser_rejects_an_object_in_a_time_position(self):
        with self.assertRaisesRegex(VisitError, "must have type time"):
            self.parser.parse_atom("near(robot0,human0,robot0)", self.lang)

    def test_grounded_motion_clauses_use_only_adjacent_slots(self):
        clock = [atom for atom in self.reasoner.atoms if atom.pred.name == "next"]
        self.assertEqual({str(atom) for atom in clock}, {"next(past2,past1)", "next(past1,now)"})
        clock_pairs = {tuple(atom.time_terms) for atom in clock}
        for predicate in ("approaching", "moving_away"):
            motion_clauses = [
                clause for clause in self.reasoner.rgm.grounded_clauses
                if clause.head.pred.name == predicate
            ]
            self.assertTrue(motion_clauses)
            self.assertEqual({tuple(clause.head.time_terms) for clause in motion_clauses},
                             clock_pairs)

    def test_equal_final_observations_and_opposite_histories(self):
        initial = self.make_initial(demo_observations())
        queries = self.reasoner.predict_by_atom
        for name in ("near(robot0,human0,now)", "fast(robot0,now)"):
            score = queries(initial, name)
            torch.testing.assert_close(score[0], score[1])
        self.assertTrue(torch.all(queries(initial, RISK) == 0))

        with torch.no_grad():
            result = self.reasoner(initial)

        self.assertTrue(torch.all(queries(result, "before(past2,now)") > 0.9))
        self.assertTrue(torch.all(queries(result, "before(now,past2)") < 0.1))
        self.assertTrue(torch.all(queries(result, "previously_seen(human0,now)") > 0.9))
        close, away = queries(result, "approaching(robot0,human0,past1,now)").tolist()
        self.assertGreater(close, 0.9)
        self.assertLess(away, 0.1)
        close, away = queries(result, "moving_away(robot0,human0,past1,now)").tolist()
        self.assertLess(close, 0.1)
        self.assertGreater(away, 0.9)
        close, away = queries(result, RISK).tolist()
        self.assertGreater(close, 0.7)
        self.assertLess(away, 0.1)

    def test_new_window_reuses_graph_without_carrying_over_derived_facts(self):
        close, _ = demo_observations()
        graph = self.reasoner.rgm
        incomplete = dict(close)
        del incomplete["tracked(human0,past1,now)"]
        with torch.no_grad():
            first = self.reasoner(self.make_initial([close]))
            second = self.reasoner(self.make_initial([incomplete]))
        self.assertIs(self.reasoner.rgm, graph)
        self.assertGreater(self.reasoner.predict_by_atom(first, RISK).item(), 0.7)
        self.assertLess(self.reasoner.predict_by_atom(second, RISK).item(), 0.1)

    def test_initial_valuation_rejects_unknown_derived_and_bad_scores(self):
        with self.assertRaisesRegex(ValueError, "Unknown ground atom"):
            self.make_initial([{"near(robot0,human0,unknown)": 1.0}])
        for name in (RISK, "next(past1,now)"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "not an observation"):
                self.make_initial([{name: 0.5}])
        for score in (-0.1, 1.1, float("nan")):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "between 0 and 1"):
                self.make_initial([{DECREASING: score}])

    def test_safety_score_is_differentiable_with_respect_to_evidence(self):
        close, _ = demo_observations()
        initial = self.make_initial([close]).requires_grad_()
        result = self.reasoner(initial)
        self.reasoner.predict_by_atom(result, RISK).sum().backward()
        self.assertTrue(torch.isfinite(initial.grad).all())
        self.assertGreater(initial.grad[0, self.reasoner.atom_strs.index(DECREASING)].item(), 0.0)


class StaticReasoningTests(unittest.TestCase):
    def test_original_synthetic_even_program(self):
        device = torch.device("cpu")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            lang, clauses, background, bk_clauses, terms, atoms = get_lang(
                GRAMMAR, LANGUAGES, "synthetic", "even", term_depth=2
            )
            graph = ReasoningGraphModule(
                clauses + bk_clauses, atoms, terms, lang, device,
                max_term_depth=2, grounding_jobs=1,
            )
            reasoner = NEUMANN(
                clauses, atoms, MessagePassingModule(SoftLogic(), device, T=2), graph,
                program_size=len(clauses), device=device, bk=background, bk_clauses=bk_clauses,
            )
        self.assertEqual(lang.get_pred_by_name("even").argument_roles, (None,))
        self.assertFalse(any(atom.is_temporal for atom in atoms))
        valuation = torch.zeros((1, len(atoms)))
        valuation[0, 0] = 1.0
        with torch.no_grad():
            result = reasoner(valuation)
        self.assertGreater(reasoner.predict_by_atom(result, "even(s(s(0)))").item(), 0.9)
        self.assertLess(reasoner.predict_by_atom(result, "even(s(0))").item(), 0.1)
