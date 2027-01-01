"""Publication-grade figure styling, recipes, FSS collapse, LaTeX macro export, and visual QC."""

from phasebench.viz.abp_mips_2d_recipe import ABPMIPS2DPhaseRecipe
from phasebench.viz.anderson_mbl_1d_recipe import AndersonMBL1DStatisticsRecipe
from phasebench.viz.chern_insulator_2d_recipe import ChernInsulator2DTopologyRecipe
from phasebench.viz.directed_percolation_1d_recipe import DirectedPercolation1DScalingRecipe
from phasebench.viz.complex_field import (
    ComplexFieldArtists,
    add_complex_colorwheel,
    complex_to_rgb,
    plot_complex_field,
)
from phasebench.viz.floquet_1d_recipe import Floquet1DLocalizationRecipe
from phasebench.viz.floquet_lindblad_1d_recipe import FloquetLindblad1DNESSRecipe
from phasebench.viz.fss import (
    FSSCollapseResult,
    FSSCurve,
    bootstrap_curve_band,
    collapse_residual,
    fit_fss_collapse,
    plot_fss_collapse,
    scale_curve,
)
from phasebench.viz.gpe_2d_vortex_recipe import GPE2DVortexRecipe
from phasebench.viz.kitaev_chain_1d_recipe import KitaevChain1DMajoranaRecipe
from phasebench.viz.kpz_1d_growth_recipe import KPZ1DFamilyVicsekRecipe
from phasebench.viz.kuramoto_noise_1d_recipe import KuramotoNoiseSyncRecipe
from phasebench.viz.landauer_erasure_1d_recipe import LandauerErasure1DBoundRecipe
from phasebench.viz.macros import export_tex_macros
from phasebench.viz.maxwell_demon_1d_recipe import MaxwellDemon1DInfoEngineRecipe
from phasebench.viz.non_hermitian_skin_1d_recipe import NonHermitianSkin1DSpectrumRecipe
from phasebench.viz.percolation_2d_recipe import Percolation2DCriticalRecipe
from phasebench.viz.qc import inspect_figure
from phasebench.viz.recipes import (
    RECIPES,
    BAOABEquipartitionRecipe,
    BrownianHeatEngineTradeoffRecipe,
    CrooksBARRecipe,
    FlashingRatchetTransportRecipe,
    GPE1DSolitonRecipe,
    Ising2DBinderCrossingRecipe,
    Ising2DOrderParamRecipe,
    Ising3DCriticalRecipe,
    JarzynskiWorkRecipe,
    KramersEscapeRecipe,
    LindbladQubitRecipe,
    Potts2DTransitionRecipe,
    SpinChainQPTRecipe,
    TDSE2DProbabilityRecipe,
    Tunneling1DRecipe,
    XY2DHelicityRecipe,
    get_recipe,
    resolve_style,
)
from phasebench.viz.spin_glass_2d_pt_recipe import SpinGlass2DPTOverlapRecipe
from phasebench.viz.stochastic_resetting_1d_recipe import StochasticResetting1DMFPTRecipe
from phasebench.viz.styles import DEFAULT_PALETTE, JOURNAL_STYLES, apply_journal_style, mm_to_inches
from phasebench.viz.swendsen_wang_2d_recipe import SwendsenWang2DClusterRecipe
from phasebench.viz.tasep_1d_recipe import TASEP1DPhaseDiagramRecipe
from phasebench.viz.tur_ring_1d_recipe import TURRing1DPrecisionBoundRecipe
from phasebench.viz.wang_landau_2d_recipe import WangLandau2DDOSRecipe

RECIPES.setdefault(Percolation2DCriticalRecipe.name, Percolation2DCriticalRecipe())
RECIPES.setdefault(Floquet1DLocalizationRecipe.name, Floquet1DLocalizationRecipe())
RECIPES.setdefault(FloquetLindblad1DNESSRecipe.name, FloquetLindblad1DNESSRecipe())
RECIPES.setdefault(TURRing1DPrecisionBoundRecipe.name, TURRing1DPrecisionBoundRecipe())
RECIPES.setdefault(SwendsenWang2DClusterRecipe.name, SwendsenWang2DClusterRecipe())
RECIPES.setdefault(GPE2DVortexRecipe.name, GPE2DVortexRecipe())
RECIPES.setdefault(StochasticResetting1DMFPTRecipe.name, StochasticResetting1DMFPTRecipe())
RECIPES.setdefault(NonHermitianSkin1DSpectrumRecipe.name, NonHermitianSkin1DSpectrumRecipe())
RECIPES.setdefault(WangLandau2DDOSRecipe.name, WangLandau2DDOSRecipe())
RECIPES.setdefault(ChernInsulator2DTopologyRecipe.name, ChernInsulator2DTopologyRecipe())
RECIPES.setdefault(ABPMIPS2DPhaseRecipe.name, ABPMIPS2DPhaseRecipe())
RECIPES.setdefault(SpinGlass2DPTOverlapRecipe.name, SpinGlass2DPTOverlapRecipe())
RECIPES.setdefault(TASEP1DPhaseDiagramRecipe.name, TASEP1DPhaseDiagramRecipe())
RECIPES.setdefault(MaxwellDemon1DInfoEngineRecipe.name, MaxwellDemon1DInfoEngineRecipe())
RECIPES.setdefault(AndersonMBL1DStatisticsRecipe.name, AndersonMBL1DStatisticsRecipe())
RECIPES.setdefault(KPZ1DFamilyVicsekRecipe.name, KPZ1DFamilyVicsekRecipe())
RECIPES.setdefault(KuramotoNoiseSyncRecipe.name, KuramotoNoiseSyncRecipe())
RECIPES.setdefault(KitaevChain1DMajoranaRecipe.name, KitaevChain1DMajoranaRecipe())
RECIPES.setdefault(DirectedPercolation1DScalingRecipe.name, DirectedPercolation1DScalingRecipe())
RECIPES.setdefault(LandauerErasure1DBoundRecipe.name, LandauerErasure1DBoundRecipe())

__all__ = [
    "DEFAULT_PALETTE",
    "FSSCollapseResult",
    "FSSCurve",
    "JOURNAL_STYLES",
    "RECIPES",
    "ABPMIPS2DPhaseRecipe",
    "AndersonMBL1DStatisticsRecipe",
    "BAOABEquipartitionRecipe",
    "BrownianHeatEngineTradeoffRecipe",
    "ChernInsulator2DTopologyRecipe",
    "ComplexFieldArtists",
    "CrooksBARRecipe",
    "DirectedPercolation1DScalingRecipe",
    "FlashingRatchetTransportRecipe",
    "Floquet1DLocalizationRecipe",
    "FloquetLindblad1DNESSRecipe",
    "GPE1DSolitonRecipe",
    "GPE2DVortexRecipe",
    "Ising2DBinderCrossingRecipe",
    "Ising2DOrderParamRecipe",
    "Ising3DCriticalRecipe",
    "JarzynskiWorkRecipe",
    "KPZ1DFamilyVicsekRecipe",
    "KitaevChain1DMajoranaRecipe",
    "KramersEscapeRecipe",
    "KuramotoNoiseSyncRecipe",
    "LandauerErasure1DBoundRecipe",
    "LindbladQubitRecipe",
    "MaxwellDemon1DInfoEngineRecipe",
    "NonHermitianSkin1DSpectrumRecipe",
    "Percolation2DCriticalRecipe",
    "Potts2DTransitionRecipe",
    "SpinChainQPTRecipe",
    "SpinGlass2DPTOverlapRecipe",
    "StochasticResetting1DMFPTRecipe",
    "SwendsenWang2DClusterRecipe",
    "TASEP1DPhaseDiagramRecipe",
    "TDSE2DProbabilityRecipe",
    "TURRing1DPrecisionBoundRecipe",
    "Tunneling1DRecipe",
    "WangLandau2DDOSRecipe",
    "XY2DHelicityRecipe",
    "add_complex_colorwheel",
    "apply_journal_style",
    "bootstrap_curve_band",
    "collapse_residual",
    "complex_to_rgb",
    "export_tex_macros",
    "fit_fss_collapse",
    "get_recipe",
    "inspect_figure",
    "mm_to_inches",
    "plot_complex_field",
    "plot_fss_collapse",
    "resolve_style",
    "scale_curve",
]
