"""
Tests for core.fitting.optimization: build_contexts, OptimizationPlanner, LmfitOptimizer, optimize().
"""

import numpy as np
import pytest

import core.fitting.optimization as optimization_module
from core.dto import ComponentDTO, ParameterDTO, RegionDTO
from core.evaluation import chi_square_contributions, chi_square_residual
from core.fitting.optimization import (
    LmfitOptimizer,
    OptimizationContext,
    OptimizationPlanner,
    OptimizedComponent,
    _norms_by_component,
    build_contexts,
    optimize,
    resolve_component_reference,
)
from core.math_models import PseudoVoigtPeakModel
from core.math_models.model_funcs import pvoigt


@pytest.fixture
def optimization_context(dto_service, region_id):
    """Build OptimizationContext from simple_collection region via build_contexts."""
    reg_dto, comp_dtos = dto_service.get_region_repr(region_id, normalized=False)
    contexts = build_contexts([(reg_dto, comp_dtos)])
    return contexts[0]


class TestResolveComponentReference:
    """Tests for resolve_component_reference (short id → full id)."""

    def test_exact_match(self):
        ids = ("pfxAAA00xx", "pfxBBB00xx")
        assert resolve_component_reference("pfxAAA00xx", ids) == "pfxAAA00xx"

    def test_unique_prefix_under_19_chars(self):
        ids = ("pfxAAA00xx", "pfxBBB00xx")
        assert resolve_component_reference("pfxAA", ids) == "pfxAAA00xx"
        assert resolve_component_reference("pfxBB", ids) == "pfxBBB00xx"
        assert resolve_component_reference("pfx", ids) is None  # ambiguous: both start with pfx
        assert resolve_component_reference("pfx", ("pfxAAA00xx",)) == "pfxAAA00xx"

    def test_filter_wrong_tokens(self):
        full = "p" + "a" * 32
        ids = (full,)
        wrong = "q" + "a" * 32
        assert resolve_component_reference(wrong, ids) is None

    def test_ambiguous_prefix_returns_none(self):
        ids = ("ab12345xx", "ab12345yy")
        assert resolve_component_reference("ab12345", ids) is None


class TestBuildContexts:
    """Tests for build_contexts."""

    def test_one_region_yields_one_context(self, dto_service, region_id):
        """Single region repr yields one OptimizationContext."""
        region_reprs = [dto_service.get_region_repr(region_id, normalized=False)]
        contexts = build_contexts(region_reprs)
        assert len(contexts) == 1
        ctx = contexts[0]
        assert ctx.id_ == region_reprs[0][0].id_
        assert ctx.x is region_reprs[0][0].x
        assert len(ctx.components) >= 1

    def test_fully_fixed_component_subtracted_and_excluded(self, dto_service, region_id):
        """Components with all params inactive (vary=False) are subtracted from y and excluded."""
        reg_dto, comp_dtos = dto_service.get_region_repr(region_id, normalized=False)
        contexts = build_contexts([(reg_dto, comp_dtos)])
        ctx = contexts[0]
        # simple_collection: constant background has only const with vary=False → fixed
        assert len(ctx.components) == 1
        assert ctx.components[0].kind == "peak"

    def test_multiple_regions_yield_multiple_contexts(self, dto_service, region_id):
        """Multiple region reprs yield one context per region."""
        reg_dto, comp_dtos = dto_service.get_region_repr(region_id, normalized=False)
        region_reprs = [(reg_dto, comp_dtos), (reg_dto, comp_dtos)]
        contexts = build_contexts(region_reprs)
        assert len(contexts) == 2
        assert contexts[0].id_ == contexts[1].id_
        assert len(contexts[0].components) == len(contexts[1].components)

    def test_expression_component_remains_in_fit_when_parameters_are_fixed(self):
        """Expression-driven components must be evaluated as their dependencies vary."""
        x = np.linspace(0, 10, 30)
        y = np.zeros_like(x)
        leader = _make_component(
            "lead123456", "r1", {"amp": 1.0, "cen": 5.0, "sig": 1.0, "frac": 0.0}
        )
        slave_params = {
            "amp": ParameterDTO(
                name="amp",
                value=1.0,
                lower=0.0,
                upper=np.inf,
                vary=False,
                expr="lead123456 * 0.5",
            ),
            "cen": ParameterDTO(
                name="cen", value=5.0, lower=-np.inf, upper=np.inf, vary=False, expr=None
            ),
            "sig": ParameterDTO(
                name="sig", value=1.0, lower=0.0, upper=np.inf, vary=False, expr=None
            ),
            "frac": ParameterDTO(
                name="frac", value=0.0, lower=0.0, upper=1.0, vary=False, expr=None
            ),
        }
        slave = ComponentDTO(
            id_="slave12345",
            parent_id="r1",
            normalized=False,
            parameters=slave_params,
            model=PseudoVoigtPeakModel(),
            kind="peak",
        )
        reg = RegionDTO(id_="r1", parent_id="s1", normalized=False, x=x, y=y)
        contexts = build_contexts([(reg, (leader, slave))])
        assert {component.id_ for component in contexts[0].components} == {
            "lead123456",
            "slave12345",
        }


def _make_component(
    comp_id: str,
    parent_id: str,
    params: dict[str, float],
    *,
    amp_expr: str | None = None,
    cen_expr: str | None = None,
) -> ComponentDTO:
    """Create a minimal ComponentDTO for testing."""
    param_dtos = {}
    for name, val in params.items():
        expr = None
        if name == "amp":
            expr = amp_expr
        elif name == "cen":
            expr = cen_expr
        param_dtos[name] = ParameterDTO(
            name=name,
            value=val,
            lower=-np.inf if name != "amp" else 0,
            upper=np.inf if name != "frac" else 1,
            vary=True,
            expr=expr,
        )
    return ComponentDTO(
        id_=comp_id,
        parent_id=parent_id,
        normalized=False,
        parameters=param_dtos,
        model=PseudoVoigtPeakModel(),
        kind="peak",
    )


class TestOptimizationPlanner:
    """Tests for OptimizationPlanner.get_groups."""

    def test_single_context_single_component_returns_one_group(self, optimization_context):
        """Single context with one component yields one group."""
        planner = OptimizationPlanner()
        groups = planner.get_groups((optimization_context,))
        assert len(groups) == 1
        assert len(groups[0]) == 1
        assert groups[0][0] is optimization_context

    def test_two_independent_contexts_returns_two_groups(self):
        """Two contexts with no parameter dependencies yield two groups."""
        x = np.linspace(0, 10, 50)
        y = np.zeros_like(x)

        cmp1 = _make_component("p1", "r1", {"amp": 1, "cen": 5, "sig": 1, "frac": 0})
        cmp2 = _make_component("p2", "r2", {"amp": 1, "cen": 5, "sig": 1, "frac": 0})

        ctx1 = OptimizationContext("r1", "s1", False, x, y, (cmp1,))
        ctx2 = OptimizationContext("r2", "s1", False, x, y, (cmp2,))

        planner = OptimizationPlanner()
        groups = planner.get_groups((ctx1, ctx2))
        assert len(groups) == 2
        assert (ctx1,) in groups
        assert (ctx2,) in groups

    def test_components_with_expr_dependency_grouped_together(self):
        """Contexts sharing components via expr are grouped together."""
        x = np.linspace(0, 10, 50)
        y = np.zeros_like(x)

        cmp1 = _make_component("p1", "r1", {"amp": 1, "cen": 5, "sig": 1, "frac": 0})
        cmp2 = _make_component(
            "p2", "r1", {"amp": 1, "cen": 5, "sig": 1, "frac": 0}, amp_expr="2 * p1"
        )

        ctx = OptimizationContext("r1", "s1", False, x, y, (cmp1, cmp2))

        planner = OptimizationPlanner()
        groups = planner.get_groups((ctx,))
        assert len(groups) == 1
        assert len(groups[0]) == 1
        assert groups[0][0] is ctx

    def test_planner_resolves_short_component_ref_in_expr(self):
        """Short prefix in expr links to the unique full component id for grouping."""
        x = np.linspace(0, 10, 50)
        y = np.zeros_like(x)

        cmp1 = _make_component("peakAA01xx", "r1", {"amp": 1, "cen": 5, "sig": 1, "frac": 0})
        cmp2 = _make_component(
            "peakBB01xx",
            "r1",
            {"amp": 1, "cen": 5, "sig": 1, "frac": 0},
            amp_expr="2 * peakAA",
        )

        ctx = OptimizationContext("r1", "s1", False, x, y, (cmp1, cmp2))

        planner = OptimizationPlanner()
        groups = planner.get_groups((ctx,))
        assert len(groups) == 1
        assert groups[0][0] is ctx

    def test_region_with_two_expr_cliques_keeps_all_linked_contexts(self):
        """A region spanning two component cliques must not split their partners apart."""
        x = np.linspace(-5, 5, 80)
        y = np.exp(-(x**2)) + 0.1

        id_a = "pa3cf67e3aec942db988d3d93e635b014"
        id_b = "pb1111111111111111111111111111111"
        id_d = "pd3333333333333333333333333333333"
        id_e = "pe4444444444444444444444444444444"

        pa = _make_component(id_a, "r1", {"amp": 1, "cen": 0, "sig": 1, "frac": 0})
        pd = _make_component(id_d, "r1", {"amp": 1, "cen": 1, "sig": 1, "frac": 0})
        pb = _make_component(id_b, "r2", {"amp": 1, "cen": 0, "sig": 1, "frac": 0}, cen_expr=id_a)
        pe = _make_component(id_e, "r3", {"amp": 1, "cen": 0, "sig": 1, "frac": 0}, cen_expr=id_d)

        from core.dto import RegionDTO

        ra = RegionDTO(id_="r1", parent_id="s1", normalized=False, x=x, y=y.copy())
        rb = RegionDTO(id_="r2", parent_id="s2", normalized=False, x=x, y=y.copy())
        re = RegionDTO(id_="r3", parent_id="s3", normalized=False, x=x, y=y.copy())
        ctxs = build_contexts([(ra, [pa, pd]), (rb, [pb]), (re, [pe])])

        groups = OptimizationPlanner().get_groups(ctxs)
        assert len(groups) == 1
        assert {ctx.id_ for ctx in groups[0]} == {"r1", "r2", "r3"}

        result = optimize(ctxs, method="least_squares")
        by_id = {r.component_id: r for r in result}
        assert np.isclose(by_id[id_b].parameters["cen"], by_id[id_a].parameters["cen"])
        assert np.isclose(by_id[id_e].parameters["cen"], by_id[id_d].parameters["cen"])


class TestLmfitOptimizer:
    """Tests for LmfitOptimizer."""

    def test_optimize_returns_optimized_component(self, optimization_context):
        """Optimizer returns OptimizedComponent with correct structure."""
        optimizer = LmfitOptimizer()
        result = optimizer.optimize((optimization_context,), method="least_squares")

        assert len(result) >= 1
        for opt in result:
            assert isinstance(opt, OptimizedComponent)
            assert isinstance(opt.component_id, str)
            assert isinstance(opt.parameters, dict)
            for k, v in opt.parameters.items():
                assert isinstance(k, str)
                assert isinstance(v, (int, float))
                assert np.isfinite(v)

    def test_optimize_produces_finite_parameters(self, optimization_context):
        """Optimization produces finite parameter values."""
        optimizer = LmfitOptimizer()
        result = optimizer.optimize((optimization_context,), method="least_squares")

        for opt in result:
            for name, val in opt.parameters.items():
                assert np.isfinite(val), f"{opt.component_id}.{name} = {val}"

    def test_optimize_with_short_component_ref_in_expr(self):
        """Expressions may use a short prefix (len < 19) of the referenced component id."""
        x = np.linspace(-5, 5, 100)
        y = 0.8 * np.exp(-(x**2) / 2)

        cmp1 = _make_component(
            "peakAA01xx", "r1", {"amp": 0.8, "cen": 0.0, "sig": 1.0, "frac": 0.0}
        )
        cmp2 = _make_component(
            "peakBB01xx",
            "r1",
            {"amp": 0.2, "cen": 0.0, "sig": 1.0, "frac": 0.0},
            amp_expr="peakAA * 0.25",
        )
        ctx = OptimizationContext("r1", "s1", False, x, y, (cmp1, cmp2))

        optimizer = LmfitOptimizer()
        result = optimizer.optimize((ctx,), method="least_squares")
        assert len(result) == 2
        by_id = {r.component_id: r for r in result}
        assert np.isclose(
            by_id["peakBB01xx"].parameters["amp"], by_id["peakAA01xx"].parameters["amp"] * 0.25
        )

    def test_optimize_with_scientific_notation_and_sqrt_in_expr(self):
        """Sci notation / lmfit builtins must not silently drop the constraint."""
        x = np.linspace(-5, 5, 100)
        y = 0.8 * np.exp(-(x**2) / 2)

        cmp1 = _make_component(
            "peakAA01xx", "r1", {"amp": 0.8, "cen": 0.0, "sig": 1.0, "frac": 0.0}
        )
        cmp2 = _make_component(
            "peakBB01xx",
            "r1",
            {"amp": 0.2, "cen": 0.0, "sig": 1.0, "frac": 0.0},
            amp_expr="sqrt(peakAA * peakAA) * 1.0e0 * 0.25",
        )
        ctx = OptimizationContext("r1", "s1", False, x, y, (cmp1, cmp2))

        result = LmfitOptimizer().optimize((ctx,), method="least_squares")
        by_id = {r.component_id: r for r in result}
        assert np.isclose(
            by_id["peakBB01xx"].parameters["amp"], by_id["peakAA01xx"].parameters["amp"] * 0.25
        )


class TestChiSquareObjective:
    """The fitter minimizes the same Poisson chi-squared shown on the plot."""

    def test_residual_squares_equal_chi_square(self) -> None:
        """Squared residuals sum to Σ (y - model)² / max(|y|, 1)."""
        x = np.linspace(0.0, 10.0, 40)
        measured = np.linspace(10.0, 400.0, 40)
        component = _make_component("p1", "r1", {"amp": 50.0, "cen": 5.0, "sig": 1.0, "frac": 0.0})
        ctx = OptimizationContext("r1", "s1", False, x, measured, (component,), measured_y=measured)
        params = LmfitOptimizer()._to_params((component,))
        residual = LmfitOptimizer.residual(params, (ctx,))
        model = component.model.evaluate(x, measured, amp=50.0, cen=5.0, sig=1.0, frac=0.0)
        assert np.allclose(residual, chi_square_residual(measured - model, measured))
        assert np.isclose(
            float(np.sum(residual**2)),
            float(np.sum(chi_square_contributions(measured, model))),
        )

    def test_build_contexts_keeps_weights_on_measured_intensity(
        self, dto_service, region_id: str
    ) -> None:
        """Fixed backgrounds are removed from the target, not from the variance."""
        region, components = dto_service.get_region_repr(region_id, normalized=False)
        ctx = build_contexts([(region, components)])[0]
        assert ctx.measured_y is not None
        assert np.allclose(ctx.measured_y, region.y)
        assert not np.allclose(ctx.y, region.y)

    def test_optimize_reduces_chi_square_of_a_counts_peak(self) -> None:
        """A poor starting peak is moved toward the chi-squared minimum."""
        x = np.linspace(-6.0, 6.0, 121)
        measured = pvoigt(x, 4000.0, 0.2, 1.1, 0.1)
        component = _make_component(
            "p1", "r1", {"amp": 1500.0, "cen": 1.4, "sig": 2.0, "frac": 0.6}
        )
        ctx = OptimizationContext("r1", "s1", False, x, measured, (component,), measured_y=measured)

        def _chi2(params: dict[str, float]) -> float:
            model = component.model.evaluate(x, measured, **params)
            return float(np.sum(chi_square_contributions(measured, model)))

        before = _chi2({"amp": 1500.0, "cen": 1.4, "sig": 2.0, "frac": 0.6})
        result = optimize((ctx,), method="least_squares")
        fitted = result[0].parameters
        assert _chi2(fitted) < before
        assert fitted["cen"] == pytest.approx(0.2, abs=0.05)


class TestSolverNormalization:
    """Intensity parameters are O(1) inside the solver and raw in the result."""

    def test_solver_sees_scaled_amplitude(self) -> None:
        """An amplitude of several thousand is divided by the intensity span."""
        x = np.linspace(0.0, 10.0, 40)
        measured = np.linspace(1000.0, 5000.0, 40)
        component = _make_component(
            "p1", "r1", {"amp": 4000.0, "cen": 5.0, "sig": 1.0, "frac": 0.0}
        )
        ctx = build_contexts(
            [(RegionDTO(id_="r1", parent_id="s1", normalized=False, x=x, y=measured), (component,))]
        )[0]
        assert ctx.norm_scale == pytest.approx(4000.0)
        optimizer = LmfitOptimizer()
        optimizer._build_component_index((component,))
        optimizer._norm_by_component = _norms_by_component((ctx,))
        params = optimizer._to_params((component,))
        assert params["p1_amp"].value == pytest.approx(1.0)
        assert params["p1_cen"].value == pytest.approx(5.0)

    def test_expression_ratio_stays_in_raw_counts_across_scales(self) -> None:
        """``amp = other * 0.5`` is enforced on counts even when regions differ in scale."""
        x = np.linspace(-4.0, 4.0, 81)
        y_a = 2000.0 + 6000.0 * np.exp(-(x**2))
        y_b = 500.0 + 500.0 * np.exp(-(x**2))
        leader = _make_component(
            "peakA", "r1", {"amp": 6000.0, "cen": 0.0, "sig": 1.0, "frac": 0.0}
        )
        follower = _make_component(
            "peakB",
            "r2",
            {"amp": 1000.0, "cen": 0.0, "sig": 1.0, "frac": 0.0},
            amp_expr="peakA * 0.5",
        )
        contexts = build_contexts(
            [
                (RegionDTO(id_="r1", parent_id="s1", normalized=False, x=x, y=y_a), (leader,)),
                (RegionDTO(id_="r2", parent_id="s2", normalized=False, x=x, y=y_b), (follower,)),
            ]
        )
        result = optimize(contexts, method="least_squares")
        by_id = {item.component_id: item for item in result}
        assert by_id["peakB"].parameters["amp"] == pytest.approx(
            by_id["peakA"].parameters["amp"] * 0.5
        )
        assert by_id["peakA"].parameters["amp"] > 100.0


class TestOptimize:
    """Tests for optimize() library entry point."""

    def test_optimize_returns_tuple_of_optimized_components(self, optimization_context):
        """Entry point returns tuple of OptimizedComponent."""
        result = optimize([optimization_context], method="least_squares")

        assert isinstance(result, tuple)
        assert len(result) >= 1
        for opt in result:
            assert isinstance(opt, OptimizedComponent)
            assert opt.component_id
            assert opt.parameters

    def test_optimize_accepts_multiple_contexts(self, optimization_context):
        """Entry point handles multiple contexts (multiple groups)."""
        result = optimize([optimization_context, optimization_context], method="least_squares")
        assert len(result) >= 1

    def test_optimize_builds_expression_plan_once(self, optimization_context, monkeypatch):
        """Library entry point resolves expressions in a single pass over contexts."""
        count = {"n": 0}
        real_build = optimization_module._build_expression_plan

        def counting_plan(
            ctx: tuple[OptimizationContext, ...],
        ) -> optimization_module.OptimizationExpressionPlan:
            count["n"] += 1
            return real_build(ctx)

        monkeypatch.setattr(optimization_module, "_build_expression_plan", counting_plan)
        optimize([optimization_context], method="least_squares")
        assert count["n"] == 1
