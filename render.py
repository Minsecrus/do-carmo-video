"""
Unified Smart Render CLI for do Carmo Differential Geometry Videos (Default: 4K 60fps).

Usage:
  uv run python render.py s1_3                   # Smart hybrid 4K60 render (CE 2D CPU + ManimGL 3D GPU!)
  uv run python render.py s1_2                   # Re-render §1-2 in 4K60 hybrid
  uv run python render.py s1_3 -q l --frames     # Fast 480p15 hybrid preview + extract QA frames
  uv run python render.py s1_3 --analyze         # Dry-run: show smart engine selection without rendering
  uv run python render.py --scene <script> <Scene> -q k
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.smart_render import (  # noqa: E402
    ActSpec,
    analyze_scene,
    detect_capabilities,
    render_episode,
    render_manimce,
    render_manimgl,
    select_act_route,
)

S1_2_CE = ROOT / "ch01_curves" / "s1_2_parametrized_curves.py"
S1_2_GL = ROOT / "ch01_curves" / "s1_2_act3_helix_gl.py"

S1_3_CE = ROOT / "ch01_curves" / "s1_3_regular_curves.py"
S1_3_GL = ROOT / "ch01_curves" / "s1_3_act4_helix_arclen_gl.py"

S1_4_CE = ROOT / "ch01_curves" / "s1_4_vector_product.py"
S1_4_GL = ROOT / "ch01_curves" / "s1_4_vector_product_gl.py"

S1_5_CE = ROOT / "ch01_curves" / "s1_5_local_theory.py"
S1_5_GL = ROOT / "ch01_curves" / "s1_5_local_theory_gl.py"

S1_6_CE = ROOT / "ch01_curves" / "s1_6_local_canonical_form.py"
S1_6_GL = ROOT / "ch01_curves" / "s1_6_local_canonical_form_gl.py"

S1_7_P1 = ROOT / "ch01_curves" / "s1_7_global_part1.py"
S1_7_P2 = ROOT / "ch01_curves" / "s1_7_global_part2.py"
S1_7_VZ = ROOT / "ch01_curves" / "s1_7_global_proofs_viz.py"
S1_7_GL = ROOT / "ch01_curves" / "s1_7_global_gl.py"

S2_2_P1 = ROOT / "ch02_surfaces" / "s2_2_surfaces_part1.py"
S2_2_P2 = ROOT / "ch02_surfaces" / "s2_2_surfaces_part2.py"
S2_2_CALC = ROOT / "ch02_surfaces" / "s2_2_surfaces_calc.py"
S2_2_GL = ROOT / "ch02_surfaces" / "s2_2_surfaces_gl.py"

S2_3_P1 = ROOT / "ch02_surfaces" / "s2_3_change_params_part1.py"
S2_3_P2 = ROOT / "ch02_surfaces" / "s2_3_change_params_part2.py"
S2_3_CALC = ROOT / "ch02_surfaces" / "s2_3_change_params_calc.py"
S2_3_GL = ROOT / "ch02_surfaces" / "s2_3_change_params_gl.py"

S2_4_P1 = ROOT / "ch02_surfaces" / "s2_4_tangent_plane_part1.py"
S2_4_P2 = ROOT / "ch02_surfaces" / "s2_4_tangent_plane_part2.py"
S2_4_CALC = ROOT / "ch02_surfaces" / "s2_4_tangent_plane_calc.py"
S2_4_GL = ROOT / "ch02_surfaces" / "s2_4_tangent_plane_gl.py"

S2_5_P1 = ROOT / "ch02_surfaces" / "s2_5_first_fund_part1.py"
S2_5_P2 = ROOT / "ch02_surfaces" / "s2_5_first_fund_part2.py"
S2_5_CALC = ROOT / "ch02_surfaces" / "s2_5_first_fund_calc.py"
S2_5_GL = ROOT / "ch02_surfaces" / "s2_5_first_fund_gl.py"

S2_6_P1 = ROOT / "ch02_surfaces" / "s2_6_orientation_part1.py"
S2_6_P2 = ROOT / "ch02_surfaces" / "s2_6_orientation_part2.py"
S2_6_GL = ROOT / "ch02_surfaces" / "s2_6_orientation_gl.py"

S2_7_P1 = ROOT / "ch02_surfaces" / "s2_7_compact_orientable_part1.py"
S2_7_P2 = ROOT / "ch02_surfaces" / "s2_7_compact_orientable_part2.py"
S2_7_GL = ROOT / "ch02_surfaces" / "s2_7_compact_orientable_gl.py"

S2_8_P1 = ROOT / "ch02_surfaces" / "s2_8_geometric_area_part1.py"
S2_8_P2 = ROOT / "ch02_surfaces" / "s2_8_geometric_area_part2.py"
S2_8_GL = ROOT / "ch02_surfaces" / "s2_8_geometric_area_gl.py"

S3_2_P1 = ROOT / "ch03_gauss_map" / "s3_2_gauss_map_part1.py"
S3_2_P2 = ROOT / "ch03_gauss_map" / "s3_2_gauss_map_part2.py"
S3_2_CALC = ROOT / "ch03_gauss_map" / "s3_2_gauss_map_calc.py"
S3_2_GL = ROOT / "ch03_gauss_map" / "s3_2_gauss_map_gl.py"

EPISODES: dict[str, tuple[list[ActSpec], Path]] = {
    "s1_2": (
        [
            ActSpec("Act1Intro", ce_script=S1_2_CE, ce_scene="Act1Intro"),
            ActSpec("Act2Definition", ce_script=S1_2_CE, ce_scene="Act2Definition"),
            ActSpec(
                "Act3Helix3D",
                ce_script=S1_2_CE,
                ce_scene="Act3Helix3D",
                gl_script=S1_2_GL,
                gl_scene="Act3Helix3DGL",
            ),
            ActSpec("Act4SameTraceDiffSpeed", ce_script=S1_2_CE, ce_scene="Act4SameTraceDiffSpeed"),
            ActSpec("Act5CuspsAndSelfIntersection", ce_script=S1_2_CE, ce_scene="Act5CuspsAndSelfIntersection"),
            ActSpec("Act6Outro", ce_script=S1_2_CE, ce_scene="Act6Outro"),
        ],
        ROOT / "output" / "do_carmo_1_2_parametrized_curves_4k60.mp4",
    ),
    "s1_3": (
        [
            ActSpec("Act1RegularIntro", ce_script=S1_3_CE, ce_scene="Act1RegularIntro"),
            ActSpec("Act2ArcLengthIntuition", ce_script=S1_3_CE, ce_scene="Act2ArcLengthIntuition"),
            ActSpec("Act3Reparametrization", ce_script=S1_3_CE, ce_scene="Act3Reparametrization"),
            ActSpec("Act4HelixArcLengthGL", gl_script=S1_3_GL, gl_scene="Act4HelixArcLengthGL"),
            ActSpec("Act5WhyUnitSpeedMatters", ce_script=S1_3_CE, ce_scene="Act5WhyUnitSpeedMatters"),
            ActSpec("Act6RegularOutro", ce_script=S1_3_CE, ce_scene="Act6RegularOutro"),
        ],
        ROOT / "output" / "do_carmo_1_3_regular_curves_arc_length_4k60.mp4",
    ),
    "s1_4": (
        [
            ActSpec("Act1OrientationIntro", ce_script=S1_4_CE, ce_scene="Act1OrientationIntro"),
            ActSpec("Act2IntrinsicDef", ce_script=S1_4_CE, ce_scene="Act2IntrinsicDef"),
            ActSpec("Act3Cross3DGL", gl_script=S1_4_GL, gl_scene="Act3Cross3DGL"),
            ActSpec("Act4LagrangeIdentity", ce_script=S1_4_CE, ce_scene="Act4LagrangeIdentity"),
            ActSpec("Act5TripleProduct3DGL", gl_script=S1_4_GL, gl_scene="Act5TripleProduct3DGL"),
            ActSpec("Act6TripleVecAndCounterexample", ce_script=S1_4_CE, ce_scene="Act6TripleVecAndCounterexample"),
            ActSpec("Act7FrenetBridgeGL", gl_script=S1_4_GL, gl_scene="Act7FrenetBridgeGL"),
            ActSpec("Act8VectorProductOutro", ce_script=S1_4_CE, ce_scene="Act8VectorProductOutro"),
        ],
        ROOT / "output" / "do_carmo_1_4_vector_product_4k60.mp4",
    ),
    "s1_5": (
        [
            ActSpec("Act1CurvatureIntro", ce_script=S1_5_CE, ce_scene="Act1CurvatureIntro"),
            ActSpec("Act2FrenetPlanesGL", gl_script=S1_5_GL, gl_scene="Act2FrenetPlanesGL"),
            ActSpec("Act3TorsionProof", ce_script=S1_5_CE, ce_scene="Act3TorsionProof"),
            ActSpec("Act4FrenetEquations", ce_script=S1_5_CE, ce_scene="Act4FrenetEquations"),
            ActSpec("Act4bSkewAndDarboux", ce_script=S1_5_CE, ce_scene="Act4bSkewAndDarboux"),
            ActSpec("Act5HelixCalculation", ce_script=S1_5_CE, ce_scene="Act5HelixCalculation"),
            ActSpec("Act6HelixChiralityGL", gl_script=S1_5_GL, gl_scene="Act6HelixChiralityGL"),
            ActSpec("Act7GeneralFormulas", ce_script=S1_5_CE, ce_scene="Act7GeneralFormulas"),
            ActSpec("Act8ZeroCurvatureCounterexampleGL", gl_script=S1_5_GL, gl_scene="Act8ZeroCurvatureCounterexampleGL"),
            ActSpec("Act9FundamentalTheorem", ce_script=S1_5_CE, ce_scene="Act9FundamentalTheorem"),
            ActSpec("Act10RigidMotionUniquenessGL", gl_script=S1_5_GL, gl_scene="Act10RigidMotionUniquenessGL"),
            ActSpec("Act11LocalTheoryOutro", ce_script=S1_5_CE, ce_scene="Act11LocalTheoryOutro"),
        ],
        ROOT / "output" / "do_carmo_1_5_local_theory_4k60.mp4",
    ),
    "s1_6": (
        [
            ActSpec("Act1CanonicalIntro", ce_script=S1_6_CE, ce_scene="Act1CanonicalIntro"),
            ActSpec("Act2TaylorDerivation", ce_script=S1_6_CE, ce_scene="Act2TaylorDerivation"),
            ActSpec("Act3Canonical3DProjectionsGL", gl_script=S1_6_GL, gl_scene="Act3Canonical3DProjectionsGL"),
            ActSpec("Act4ThreeProjections2D", ce_script=S1_6_CE, ce_scene="Act4ThreeProjections2D"),
            ActSpec("Act5GeometricCorollaries", ce_script=S1_6_CE, ce_scene="Act5GeometricCorollaries"),
            ActSpec("Act6CrossingAndLimitPlaneGL", gl_script=S1_6_GL, gl_scene="Act6CrossingAndLimitPlaneGL"),
            ActSpec("Act7ExamplesAndOsculatingCircle", ce_script=S1_6_CE, ce_scene="Act7ExamplesAndOsculatingCircle"),
            ActSpec("Act8DegenerateCounterexamplesGL", gl_script=S1_6_GL, gl_scene="Act8DegenerateCounterexamplesGL"),
            ActSpec("Act9CanonicalOutro", ce_script=S1_6_CE, ce_scene="Act9CanonicalOutro"),
        ],
        ROOT / "output" / "do_carmo_1_6_local_canonical_form_4k60.mp4",
    ),
    "s1_7": (
        [
            ActSpec("Act1GlobalIntro", ce_script=S1_7_P1, ce_scene="Act1GlobalIntro"),
            ActSpec("Act2TurningAndConvexity", ce_script=S1_7_P1, ce_scene="Act2TurningAndConvexity"),
            ActSpec("Act3TangentWinding3DGL", gl_script=S1_7_GL, gl_scene="Act3TangentWinding3DGL"),
            ActSpec("Act4IsoperimetricIntuition", ce_script=S1_7_P1, ce_scene="Act4IsoperimetricIntuition"),
            ActSpec("Act5aGreenStripsAndAuxCircle", ce_script=S1_7_VZ, ce_scene="Act5aGreenStripsAndAuxCircle"),
            ActSpec("Act5bCauchySchwarzAndEquality", ce_script=S1_7_VZ, ce_scene="Act5bCauchySchwarzAndEquality"),
            ActSpec("Act6FourVertexTheorem", ce_script=S1_7_P2, ce_scene="Act6FourVertexTheorem"),
            ActSpec("Act6bCurvatureWaveAnd3Vertex", ce_script=S1_7_VZ, ce_scene="Act6bCurvatureWaveAnd3Vertex"),
            ActSpec("Act7CurvatureCurtain3DGL", gl_script=S1_7_GL, gl_scene="Act7CurvatureCurtain3DGL"),
            ActSpec("Act8FourVertexCounterexamples", ce_script=S1_7_P2, ce_scene="Act8FourVertexCounterexamples"),
            ActSpec("Act9aCroftonSegmentProjection", ce_script=S1_7_VZ, ce_scene="Act9aCroftonSegmentProjection"),
            ActSpec("Act9CauchyCrofton", ce_script=S1_7_P2, ce_scene="Act9CauchyCrofton"),
            ActSpec("Act10CroftonVolume3DGL", gl_script=S1_7_GL, gl_scene="Act10CroftonVolume3DGL"),
            ActSpec("Act11BarbierAndCh1Outro", ce_script=S1_7_P2, ce_scene="Act11BarbierAndCh1Outro"),
        ],
        ROOT / "output" / "do_carmo_1_7_global_plane_curves_4k60.mp4",
    ),
    "s2_2": (
        [
            ActSpec("Act1SurfacesIntro", ce_script=S2_2_P1, ce_scene="Act1SurfacesIntro"),
            ActSpec("Act2PatchMapping3DGL", gl_script=S2_2_GL, gl_scene="Act2PatchMapping3DGL"),
            ActSpec("Act3RegularSurfaceDef", ce_script=S2_2_P1, ce_scene="Act3RegularSurfaceDef"),
            ActSpec("Act3bJacobianWorkedGL", gl_script=S2_2_GL, gl_scene="Act3bJacobianWorkedGL"),
            ActSpec("Act4Counterexamples3DGL", gl_script=S2_2_GL, gl_scene="Act4Counterexamples3DGL"),
            ActSpec("Act5Figure8Tear2D", ce_script=S2_2_P1, ce_scene="Act5Figure8Tear2D"),
            ActSpec("Act6SphereAtlases3DGL", gl_script=S2_2_GL, gl_scene="Act6SphereAtlases3DGL"),
            ActSpec("Act7SphereAndGraphProofs", ce_script=S2_2_P1, ce_scene="Act7SphereAndGraphProofs"),
            ActSpec("Act8InverseImageProof", ce_script=S2_2_P2, ce_scene="Act8InverseImageProof"),
            ActSpec("Act8bIFTWorked2D", ce_script=S2_2_CALC, ce_scene="Act8bIFTWorked2D"),
            ActSpec("Act9HyperboloidPhase3DGL", gl_script=S2_2_GL, gl_scene="Act9HyperboloidPhase3DGL"),
            ActSpec("Act10TorusAndRevolution3DGL", gl_script=S2_2_GL, gl_scene="Act10TorusAndRevolution3DGL"),
            ActSpec("Act11Prop2ExamplesAndProp3", ce_script=S2_2_P2, ce_scene="Act11Prop2ExamplesAndProp3"),
            ActSpec("Act12SurfacesOutro", ce_script=S2_2_P2, ce_scene="Act12SurfacesOutro"),
        ],
        ROOT / "output" / "do_carmo_2_2_regular_surfaces_4k60.mp4",
    ),
    "s2_3": (
        [
            ActSpec("Act1IntroMotivation", ce_script=S2_3_P1, ce_scene="Act1IntroMotivation"),
            ActSpec("Act2OverlapCharts3DGL", gl_script=S2_3_GL, gl_scene="Act2OverlapCharts3DGL"),
            ActSpec("Act3TransitionDefAndTrap", ce_script=S2_3_P1, ce_scene="Act3TransitionDefAndTrap"),
            ActSpec("Act4Thickening3DGL", gl_script=S2_3_GL, gl_scene="Act4Thickening3DGL"),
            ActSpec("Act5Prop1RigorousProof", ce_script=S2_3_P1, ce_scene="Act5Prop1RigorousProof"),
            ActSpec("Act5bThickeningWorked2D", ce_script=S2_3_CALC, ce_scene="Act5bThickeningWorked2D"),
            ActSpec("Act6StereoInversion3DGL", gl_script=S2_3_GL, gl_scene="Act6StereoInversion3DGL"),
            ActSpec("Act7InversionCalcAndCounterex", ce_script=S2_3_P1, ce_scene="Act7InversionCalcAndCounterex"),
            ActSpec("Act8DiffFuncAndInvariance", ce_script=S2_3_P2, ce_scene="Act8DiffFuncAndInvariance"),
            ActSpec("Act9HeightAndDist3DGL", gl_script=S2_3_GL, gl_scene="Act9HeightAndDist3DGL"),
            ActSpec("Act10DistAndAbsZCalc", ce_script=S2_3_P2, ce_scene="Act10DistAndAbsZCalc"),
            ActSpec("Act11SurfaceMapsAndDiffeo", ce_script=S2_3_P2, ce_scene="Act11SurfaceMapsAndDiffeo"),
            ActSpec("Act12DiffeoGallery3DGL", gl_script=S2_3_GL, gl_scene="Act12DiffeoGallery3DGL"),
            ActSpec("Act13OutroAndManifold", ce_script=S2_3_P2, ce_scene="Act13OutroAndManifold"),
        ],
        ROOT / "output" / "do_carmo_2_3_change_of_parameters_4k60.mp4",
    ),
    "s2_4": (
        [
            ActSpec("Act1TangentIntro", ce_script=S2_4_P1, ce_scene="Act1TangentIntro"),
            ActSpec("Act2CurveVelocities3DGL", gl_script=S2_4_GL, gl_scene="Act2CurveVelocities3DGL"),
            ActSpec("Act3Prop1TangentProof", ce_script=S2_4_P1, ce_scene="Act3Prop1TangentProof"),
            ActSpec("Act4BasisAndNormalFormulas", ce_script=S2_4_P1, ce_scene="Act4BasisAndNormalFormulas"),
            ActSpec("Act4bTangentPlaneWorked3DGL", gl_script=S2_4_GL, gl_scene="Act4bTangentPlaneWorked3DGL"),
            ActSpec("Act5SaddleSphereCone3DGL", gl_script=S2_4_GL, gl_scene="Act5SaddleSphereCone3DGL"),
            ActSpec("Act6Pushforward3DGL", gl_script=S2_4_GL, gl_scene="Act6Pushforward3DGL"),
            ActSpec("Act7Prop2DiffProof", ce_script=S2_4_P2, ce_scene="Act7Prop2DiffProof"),
            ActSpec("Act8ClassicDiffExamples", ce_script=S2_4_P2, ce_scene="Act8ClassicDiffExamples"),
            ActSpec("Act8bArchimedesWorked2D", ce_script=S2_4_CALC, ce_scene="Act8bArchimedesWorked2D"),
            ActSpec("Act9HeightDistNormals3DGL", gl_script=S2_4_GL, gl_scene="Act9HeightDistNormals3DGL"),
            ActSpec("Act10InverseFuncThm", ce_script=S2_4_P2, ce_scene="Act10InverseFuncThm"),
            ActSpec("Act11WrapAndFold3DGL", gl_script=S2_4_GL, gl_scene="Act11WrapAndFold3DGL"),
            ActSpec("Act12TangentOutro", ce_script=S2_4_P2, ce_scene="Act12TangentOutro"),
        ],
        ROOT / "output" / "do_carmo_2_4_tangent_plane_4k60.mp4",
    ),
    "s2_5": (
        [
            ActSpec("Act1IntroMetric", ce_script=S2_5_P1, ce_scene="Act1IntroMetric"),
            ActSpec("Act2DefAndEFG", ce_script=S2_5_P1, ce_scene="Act2DefAndEFG"),
            ActSpec("Act2bParaboloidMetricWorked2D", ce_script=S2_5_CALC, ce_scene="Act2bParaboloidMetricWorked2D"),
            ActSpec("Act3PatchDistortion3DGL", gl_script=S2_5_GL, gl_scene="Act3PatchDistortion3DGL"),
            ActSpec("Act4ClassicEFGPart1", ce_script=S2_5_P1, ce_scene="Act4ClassicEFGPart1"),
            ActSpec("Act5HelicoidAndCyl3DGL", gl_script=S2_5_GL, gl_scene="Act5HelicoidAndCyl3DGL"),
            ActSpec("Act6ClassicEFGPart2AndWarn", ce_script=S2_5_P1, ce_scene="Act6ClassicEFGPart2AndWarn"),
            ActSpec("Act7ArcLengthAndAngle", ce_script=S2_5_P2, ce_scene="Act7ArcLengthAndAngle"),
            ActSpec("Act8LoxodromeDerivation", ce_script=S2_5_P2, ce_scene="Act8LoxodromeDerivation"),
            ActSpec("Act9Loxodrome3DGL", gl_script=S2_5_GL, gl_scene="Act9Loxodrome3DGL"),
            ActSpec("Act10AreaDefAndInvariance", ce_script=S2_5_P2, ce_scene="Act10AreaDefAndInvariance"),
            ActSpec("Act11TorusAndArchimedesCalc", ce_script=S2_5_P2, ce_scene="Act11TorusAndArchimedesCalc"),
            ActSpec("Act12TorusAndArchZone3DGL", gl_script=S2_5_GL, gl_scene="Act12TorusAndArchZone3DGL"),
            ActSpec("Act13FirstFundOutro", ce_script=S2_5_P2, ce_scene="Act13FirstFundOutro"),
        ],
        ROOT / "output" / "do_carmo_2_5_first_fundamental_form_4k60.mp4",
    ),
    "s2_6": (
        [
            ActSpec("Act1OrientationIntro", ce_script=S2_6_P1, ce_scene="Act1OrientationIntro"),
            ActSpec("Act2BasisAndJacobian", ce_script=S2_6_P1, ce_scene="Act2BasisAndJacobian"),
            ActSpec("Act3DefOrientableAndCharts", ce_script=S2_6_P1, ce_scene="Act3DefOrientableAndCharts"),
            ActSpec("Act4SphereStereo3DGL", gl_script=S2_6_GL, gl_scene="Act4SphereStereo3DGL"),
            ActSpec("Act5Prop1NormalFieldProof", ce_script=S2_6_P1, ce_scene="Act5Prop1NormalFieldProof"),
            ActSpec("Act6CylVsMobius3DGL", gl_script=S2_6_GL, gl_scene="Act6CylVsMobius3DGL"),
            ActSpec("Act7MobiusGluingAndCalc", ce_script=S2_6_P2, ce_scene="Act7MobiusGluingAndCalc"),
            ActSpec("Act8MobiusRigorousProof", ce_script=S2_6_P2, ce_scene="Act8MobiusRigorousProof"),
            ActSpec("Act9TwistParity3DGL", gl_script=S2_6_GL, gl_scene="Act9TwistParity3DGL"),
            ActSpec("Act10Prop2RegularValue", ce_script=S2_6_P2, ce_scene="Act10Prop2RegularValue"),
            ActSpec("Act11LevelSetsGrad3DGL", gl_script=S2_6_GL, gl_scene="Act11LevelSetsGrad3DGL"),
            ActSpec("Act12DiffeoAntipodalAndClosed", ce_script=S2_6_P2, ce_scene="Act12DiffeoAntipodalAndClosed"),
            ActSpec("Act13KleinBottle3DGL", gl_script=S2_6_GL, gl_scene="Act13KleinBottle3DGL"),
            ActSpec("Act14OrientationOutro", ce_script=S2_6_P2, ce_scene="Act14OrientationOutro"),
        ],
        ROOT / "output" / "do_carmo_2_6_orientation_4k60.mp4",
    ),
    "s2_7": (
        [
            ActSpec("Act1CompactIntro", ce_script=S2_7_P1, ce_scene="Act1CompactIntro"),
            ActSpec("Act2LocalTubeAndIFT", ce_script=S2_7_P1, ce_scene="Act2LocalTubeAndIFT"),
            ActSpec("Act3WorkedSphereJacobian", ce_script=S2_7_P1, ce_scene="Act3WorkedSphereJacobian"),
            ActSpec("Act4SphereTorusTube3DGL", gl_script=S2_7_GL, gl_scene="Act4SphereTorusTube3DGL"),
            ActSpec("Act5GlobalTubeCompactProof", ce_script=S2_7_P1, ce_scene="Act5GlobalTubeCompactProof"),
            ActSpec("Act6NonCompactCounterex3DGL", gl_script=S2_7_GL, gl_scene="Act6NonCompactCounterex3DGL"),
            ActSpec("Act7SignedDistAndRegularVal", ce_script=S2_7_P2, ce_scene="Act7SignedDistAndRegularVal"),
            ActSpec("Act8ParallelOffsets3DGL", gl_script=S2_7_GL, gl_scene="Act8ParallelOffsets3DGL"),
            ActSpec("Act9WorkedSignedDistCalc", ce_script=S2_7_P2, ce_scene="Act9WorkedSignedDistCalc"),
            ActSpec("Act10ExtendToR3AndBump", ce_script=S2_7_P2, ce_scene="Act10ExtendToR3AndBump"),
            ActSpec("Act11GlobalFieldAndPinch3DGL", gl_script=S2_7_GL, gl_scene="Act11GlobalFieldAndPinch3DGL"),
            ActSpec("Act12CompactOutro", ce_script=S2_7_P2, ce_scene="Act12CompactOutro"),
        ],
        ROOT / "output" / "do_carmo_2_7_compact_orientable_4k60.mp4",
    ),
    "s2_8": (
        [
            ActSpec("Act1AreaParadoxIntro", ce_script=S2_8_P1, ce_scene="Act1AreaParadoxIntro"),
            ActSpec("Act2SchwarzDerivation", ce_script=S2_8_P1, ce_scene="Act2SchwarzDerivation"),
            ActSpec("Act3SchwarzLantern3DGL", gl_script=S2_8_GL, gl_scene="Act3SchwarzLantern3DGL"),
            ActSpec("Act4SchwarzWorkedCalc", ce_script=S2_8_P1, ce_scene="Act4SchwarzWorkedCalc"),
            ActSpec("Act5ProjAreaLemma", ce_script=S2_8_P1, ce_scene="Act5ProjAreaLemma"),
            ActSpec("Act6TangentProj3DGL", gl_script=S2_8_GL, gl_scene="Act6TangentProj3DGL"),
            ActSpec("Act7DoCarmoMainThm", ce_script=S2_8_P2, ce_scene="Act7DoCarmoMainThm"),
            ActSpec("Act8SphereCap3DGL", gl_script=S2_8_GL, gl_scene="Act8SphereCap3DGL"),
            ActSpec("Act9WorkedCapCalc", ce_script=S2_8_P2, ce_scene="Act9WorkedCapCalc"),
            ActSpec("Act10FixSchwarzAndMinkowski", ce_script=S2_8_P2, ce_scene="Act10FixSchwarzAndMinkowski"),
            ActSpec("Act11MinkowskiShell3DGL", gl_script=S2_8_GL, gl_scene="Act11MinkowskiShell3DGL"),
            ActSpec("Act12Ch2FinaleOutro", ce_script=S2_8_P2, ce_scene="Act12Ch2FinaleOutro"),
        ],
        ROOT / "output" / "do_carmo_2_8_geometric_area_4k60.mp4",
    ),
    "s3_2": (
        [
            ActSpec("Act1GaussMapIntro", ce_script=S3_2_P1, ce_scene="Act1GaussMapIntro"),
            ActSpec("Act2GaussMapDef3DGL", gl_script=S3_2_GL, gl_scene="Act2GaussMapDef3DGL"),
            ActSpec("Act3DefAndExamples2D", ce_script=S3_2_P1, ce_scene="Act3DefAndExamples2D"),
            ActSpec("Act4ClassicMaps3DGL", gl_script=S3_2_GL, gl_scene="Act4ClassicMaps3DGL"),
            ActSpec("Act5SelfAdjointProof", ce_script=S3_2_P1, ce_scene="Act5SelfAdjointProof"),
            ActSpec("Act6SecondFormAndMeusnier", ce_script=S3_2_P1, ce_scene="Act6SecondFormAndMeusnier"),
            ActSpec("Act7MeusnierSections3DGL", gl_script=S3_2_GL, gl_scene="Act7MeusnierSections3DGL"),
            ActSpec("Act8PrincipalAndEuler", ce_script=S3_2_P2, ce_scene="Act8PrincipalAndEuler"),
            ActSpec("Act9ParaboloidWorked2D", ce_script=S3_2_CALC, ce_scene="Act9ParaboloidWorked2D"),
            ActSpec("Act10GaussMeanAndPoints", ce_script=S3_2_P2, ce_scene="Act10GaussMeanAndPoints"),
            ActSpec("Act11TorusAndMonkey3DGL", gl_script=S3_2_GL, gl_scene="Act11TorusAndMonkey3DGL"),
            ActSpec("Act12UmbilicTheorem", ce_script=S3_2_P2, ce_scene="Act12UmbilicTheorem"),
            ActSpec("Act13AsymptoticAndDupin2D", ce_script=S3_2_CALC, ce_scene="Act13AsymptoticAndDupin2D"),
            ActSpec("Act14DupinSlices3DGL", gl_script=S3_2_GL, gl_scene="Act14DupinSlices3DGL"),
            ActSpec("Act15GaussMapOutro", ce_script=S3_2_P2, ce_scene="Act15GaussMapOutro"),
        ],
        ROOT / "output" / "do_carmo_3_2_gauss_map_4k60.mp4",
    ),
}


def extract_frames(results: dict[str, tuple[str, Path, float]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for act_name, (_, mp4, _) in results.items():
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(mp4),
            ],
            capture_output=True,
            text=True,
        )
        dur = float(probe.stdout.strip()) if probe.stdout.strip() else 10.0
        for idx, frac in enumerate([0.30, 0.58, 0.84], start=1):
            ts = max(0.2, min(dur - 0.3, dur * frac))
            img = out_dir / f"{act_name}_f{idx}.png"
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4), "-frames:v", "1", str(img)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    print(f">>> Extracted QA frames into {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Smart Dual-Engine Manim Renderer (Default: 4K 60fps)")
    parser.add_argument("episode", nargs="?", default="s1_3", help="Episode key (s1_2 | s1_3)")
    parser.add_argument("-q", "--quality", choices=["l", "m", "h", "k"], default="k", help="l=480p15, m=720p30, h=1080p60, k=4K60")
    parser.add_argument("--workers", type=int, default=12, help="CPU workers for Manim CE (default: 12)")
    parser.add_argument("--force", choices=["manimce", "manimgl"], default=None)
    parser.add_argument("--analyze", action="store_true", help="Inspect smart routing plan without rendering")
    parser.add_argument("--frames", action="store_true", help="Extract 3 QA frames per act")
    parser.add_argument("--scene", nargs=2, metavar=("SCRIPT", "SCENE_NAME"), help="Render a single scene file automatically")
    args = parser.parse_args()

    if args.scene:
        script_path = (ROOT / args.scene[0]).resolve()
        scene_name = args.scene[1]
        info = analyze_scene(script_path, scene_name)
        print(f"Detected framework={info.framework}, 3D_score={info.score_3d} -> {info.reason}")
        if info.framework == "manimgl":
            mp4, dt = render_manimgl(script_path, scene_name, args.quality)
        else:
            mp4, dt = render_manimce(script_path, scene_name, args.quality)
        print(f"Rendered {scene_name} in {dt:.2f}s -> {mp4}")
        return 0

    if args.episode not in EPISODES:
        print(f"Unknown episode '{args.episode}'. Available: {', '.join(EPISODES)}")
        return 1

    acts, base_out = EPISODES[args.episode]
    out_path = base_out if args.quality == "k" else base_out.with_name(base_out.stem.replace("_4k60", f"_{args.quality}") + ".mp4")

    if args.analyze:
        caps = detect_capabilities()
        print(f"Capabilities: CE={caps.has_ce}, GL={caps.has_gl}, GPU={caps.gpu_renderer}, CPU={caps.cpu_count}")
        for idx, act in enumerate(acts, 1):
            eng, sc, sn, why = select_act_route(act, caps)
            print(f"  [{idx}] {act.name:28s} -> {eng:7s} ({sc.name}:{sn}) | {why}")
        return 0

    results = render_episode(
        acts,
        out_path,
        quality=args.quality,
        workers=args.workers,
        force_engine=args.force,
    )
    if args.frames:
        extract_frames(results, ROOT / f"preview_frames_{args.episode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
