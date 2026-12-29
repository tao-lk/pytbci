"""Causal discovery algorithms adapted from causal-learn and LiNGAM.

Shortcut imports expose every algorithm, graph class, conditional independence
test, scoring function and helper at package level, for example::

    from tbci.causallearn import pc, fci, ges, boss, grasp, DirectLiNGAM
    from tbci.causallearn import CausalGraph, GeneralGraph, CIT, FisherZ

Imports stay lazy so ``import tbci.causallearn`` does not load optional
scientific dependencies until an attribute is requested.
"""

from __future__ import annotations

import importlib

_MODULE_SHORTCUTS = {
    "lingam": "tbci.causallearn.search.FCMBased.lingam",
    "CAMUV": "tbci.causallearn.search.FCMBased.lingam.CAMUV",
}

_EXPORTS = {
    # Constraint-based causal discovery
    "pc": ("tbci.causallearn.search.ConstraintBased.PC", "pc"),
    "pc_alg": ("tbci.causallearn.search.ConstraintBased.PC", "pc_alg"),
    "mvpc_alg": ("tbci.causallearn.search.ConstraintBased.PC", "mvpc_alg"),
    "get_parent_missingness_pairs": ("tbci.causallearn.search.ConstraintBased.PC", "get_parent_missingness_pairs"),
    "isempty": ("tbci.causallearn.search.ConstraintBased.PC", "isempty"),
    "get_missingness_index": ("tbci.causallearn.search.ConstraintBased.PC", "get_missingness_index"),
    "detect_parent": ("tbci.causallearn.search.ConstraintBased.PC", "detect_parent"),
    "get_parent": ("tbci.causallearn.search.ConstraintBased.PC", "get_parent"),
    "skeleton_correction": ("tbci.causallearn.search.ConstraintBased.PC", "skeleton_correction"),
    "get_adjacancy_matrix": ("tbci.causallearn.search.ConstraintBased.PC", "get_adjacancy_matrix"),
    "matrix_diff": ("tbci.causallearn.search.ConstraintBased.PC", "matrix_diff"),
    "fci": ("tbci.causallearn.search.ConstraintBased.FCI", "fci"),
    "is_uncovered_path": ("tbci.causallearn.search.ConstraintBased.FCI", "is_uncovered_path"),
    "traverseSemiDirected": ("tbci.causallearn.search.ConstraintBased.FCI", "traverseSemiDirected"),
    "traverseCircle": ("tbci.causallearn.search.ConstraintBased.FCI", "traverseCircle"),
    "existsSemiDirectedPath": ("tbci.causallearn.search.ConstraintBased.FCI", "existsSemiDirectedPath"),
    "traversePotentiallyDirected": ("tbci.causallearn.search.ConstraintBased.FCI", "traversePotentiallyDirected"),
    "existsUncoveredPdPath": ("tbci.causallearn.search.ConstraintBased.FCI", "existsUncoveredPdPath"),
    "GetUncoveredCirclePath": ("tbci.causallearn.search.ConstraintBased.FCI", "GetUncoveredCirclePath"),
    "existOnePathWithPossibleParents": ("tbci.causallearn.search.ConstraintBased.FCI", "existOnePathWithPossibleParents"),
    "getPossibleDsep": ("tbci.causallearn.search.ConstraintBased.FCI", "getPossibleDsep"),
    "fci_orient_bk": ("tbci.causallearn.search.ConstraintBased.FCI", "fci_orient_bk"),
    "is_arrow_point_allowed": ("tbci.causallearn.search.ConstraintBased.FCI", "is_arrow_point_allowed"),
    "rule0": ("tbci.causallearn.search.ConstraintBased.FCI", "rule0"),
    "reorientAllWith": ("tbci.causallearn.search.ConstraintBased.FCI", "reorientAllWith"),
    "ruleR1": ("tbci.causallearn.search.ConstraintBased.FCI", "ruleR1"),
    "ruleR2": ("tbci.causallearn.search.ConstraintBased.FCI", "ruleR2"),
    "rulesR1R2cycle": ("tbci.causallearn.search.ConstraintBased.FCI", "rulesR1R2cycle"),
    "isNoncollider": ("tbci.causallearn.search.ConstraintBased.FCI", "isNoncollider"),
    "ruleR3": ("tbci.causallearn.search.ConstraintBased.FCI", "ruleR3"),
    "ruleR5": ("tbci.causallearn.search.ConstraintBased.FCI", "ruleR5"),
    "ruleR6": ("tbci.causallearn.search.ConstraintBased.FCI", "ruleR6"),
    "ruleR7": ("tbci.causallearn.search.ConstraintBased.FCI", "ruleR7"),
    "getPath": ("tbci.causallearn.search.ConstraintBased.FCI", "getPath"),
    "doDdpOrientation": ("tbci.causallearn.search.ConstraintBased.FCI", "doDdpOrientation"),
    "ddpOrient": ("tbci.causallearn.search.ConstraintBased.FCI", "ddpOrient"),
    "ruleR4B": ("tbci.causallearn.search.ConstraintBased.FCI", "ruleR4B"),
    "rule8": ("tbci.causallearn.search.ConstraintBased.FCI", "rule8"),
    "is_possible_parent": ("tbci.causallearn.search.ConstraintBased.FCI", "is_possible_parent"),
    "find_possible_children": ("tbci.causallearn.search.ConstraintBased.FCI", "find_possible_children"),
    "rule9": ("tbci.causallearn.search.ConstraintBased.FCI", "rule9"),
    "rule10": ("tbci.causallearn.search.ConstraintBased.FCI", "rule10"),
    "visibleEdgeHelperVisit": ("tbci.causallearn.search.ConstraintBased.FCI", "visibleEdgeHelperVisit"),
    "visibleEdgeHelper": ("tbci.causallearn.search.ConstraintBased.FCI", "visibleEdgeHelper"),
    "defVisible": ("tbci.causallearn.search.ConstraintBased.FCI", "defVisible"),
    "get_color_edges": ("tbci.causallearn.search.ConstraintBased.FCI", "get_color_edges"),
    "removeByPossibleDsep": ("tbci.causallearn.search.ConstraintBased.FCI", "removeByPossibleDsep"),
    "cdnod": ("tbci.causallearn.search.ConstraintBased.CDNOD", "cdnod"),
    "cdnod_alg": ("tbci.causallearn.search.ConstraintBased.CDNOD", "cdnod_alg"),
    "mvcdnod_alg": ("tbci.causallearn.search.ConstraintBased.CDNOD", "mvcdnod_alg"),

    # Score-based causal discovery
    "ges": ("tbci.causallearn.search.ScoreBased.GES", "ges"),
    "dges": ("tbci.causallearn.search.ScoreBased.DGES", "dges"),
    "local_score_BIC_from_cov_deterministic": ("tbci.causallearn.search.ScoreBased.DGES", "local_score_BIC_from_cov_deterministic"),
    "detect_deterministic_clusters": ("tbci.causallearn.search.ScoreBased.DGES", "detect_deterministic_clusters"),
    "detect_mindc_from_data": ("tbci.causallearn.search.ScoreBased.DGES", "detect_mindc_from_data"),
    "find_cluster_neighbors": ("tbci.causallearn.search.ScoreBased.DGES", "find_cluster_neighbors"),
    "bic_exact_search": ("tbci.causallearn.search.ScoreBased.ExactSearch", "bic_exact_search"),
    "astar_shortest_path": ("tbci.causallearn.search.ScoreBased.ExactSearch", "astar_shortest_path"),
    "dp_shortest_path": ("tbci.causallearn.search.ScoreBased.ExactSearch", "dp_shortest_path"),
    "generate_parent_graph": ("tbci.causallearn.search.ScoreBased.ExactSearch", "generate_parent_graph"),
    "bic_score_node": ("tbci.causallearn.search.ScoreBased.ExactSearch", "bic_score_node"),
    "insort": ("tbci.causallearn.search.ScoreBased.ExactSearch", "insort"),
    "query_best_structure": ("tbci.causallearn.search.ScoreBased.ExactSearch", "query_best_structure"),
    "path_extension": ("tbci.causallearn.search.ScoreBased.ExactSearch", "path_extension"),
    "create_dynamic_pd": ("tbci.causallearn.search.ScoreBased.ExactSearch", "create_dynamic_pd"),
    "expand": ("tbci.causallearn.search.ScoreBased.ExactSearch", "expand"),
    "check_save": ("tbci.causallearn.search.ScoreBased.ExactSearch", "check_save"),
    "compute_dynamic_h": ("tbci.causallearn.search.ScoreBased.ExactSearch", "compute_dynamic_h"),
    "tuple_diff": ("tbci.causallearn.search.ScoreBased.ExactSearch", "tuple_diff"),
    "tuple_union": ("tbci.causallearn.search.ScoreBased.ExactSearch", "tuple_union"),
    "calm": ("tbci.causallearn.search.ScoreBased.CALM", "calm"),
    "CALM": ("tbci.causallearn.search.ScoreBased.CALM", "calm"),
    "CalmModel": ("tbci.causallearn.search.ScoreBased.CALM", "CalmModel"),

    # Permutation-based causal discovery
    "boss": ("tbci.causallearn.search.PermutationBased.BOSS", "boss"),
    "reversed_enumerate": ("tbci.causallearn.search.PermutationBased.BOSS", "reversed_enumerate"),
    "better_mutation": ("tbci.causallearn.search.PermutationBased.BOSS", "better_mutation"),
    "grasp": ("tbci.causallearn.search.PermutationBased.GRaSP", "grasp"),
    "Order": ("tbci.causallearn.search.PermutationBased.GRaSP", "Order"),
    "dfs": ("tbci.causallearn.search.PermutationBased.GRaSP", "dfs"),
    "update": ("tbci.causallearn.search.PermutationBased.GRaSP", "update"),
    "tuck": ("tbci.causallearn.search.PermutationBased.GRaSP", "tuck"),
    "get_ancestors": ("tbci.causallearn.search.PermutationBased.GRaSP", "get_ancestors"),
    "GST": ("tbci.causallearn.search.PermutationBased.gst", "GST"),
    "GSTNode": ("tbci.causallearn.search.PermutationBased.gst", "GSTNode"),

    # Function causal model and LiNGAM methods
    "ANM": ("tbci.causallearn.search.FCMBased.ANM.ANM", "ANM"),
    "PNL": ("tbci.causallearn.search.FCMBased.PNL.PNL", "PNL"),
    "PairDataset": ("tbci.causallearn.search.FCMBased.PNL.PNL", "PairDataset"),
    "MLP": ("tbci.causallearn.search.FCMBased.PNL.PNL", "MLP"),
    "DirectLiNGAM": ("tbci.causallearn.search.FCMBased.lingam", "DirectLiNGAM"),
    "ICALiNGAM": ("tbci.causallearn.search.FCMBased.lingam", "ICALiNGAM"),
    "RCD": ("tbci.causallearn.search.FCMBased.lingam", "RCD"),
    "BottomUpParceLiNGAM": ("tbci.causallearn.search.FCMBased.lingam", "BottomUpParceLiNGAM"),
    "LongitudinalLiNGAM": ("tbci.causallearn.search.FCMBased.lingam", "LongitudinalLiNGAM"),
    "MultiGroupDirectLiNGAM": ("tbci.causallearn.search.FCMBased.lingam", "MultiGroupDirectLiNGAM"),
    "VARLiNGAM": ("tbci.causallearn.search.FCMBased.lingam", "VARLiNGAM"),
    "VARMALiNGAM": ("tbci.causallearn.search.FCMBased.lingam", "VARMALiNGAM"),
    "CausalEffect": ("tbci.causallearn.search.FCMBased.lingam", "CausalEffect"),
    "BootstrapResult": ("tbci.causallearn.search.FCMBased.lingam", "BootstrapResult"),
    "TimeseriesBootstrapResult": ("tbci.causallearn.search.FCMBased.lingam", "TimeseriesBootstrapResult"),
    "LongitudinalBootstrapResult": ("tbci.causallearn.search.FCMBased.lingam", "LongitudinalBootstrapResult"),
    "print_causal_directions": ("tbci.causallearn.search.FCMBased.lingam.utils", "print_causal_directions"),
    "print_dagc": ("tbci.causallearn.search.FCMBased.lingam.utils", "print_dagc"),
    "make_prior_knowledge": ("tbci.causallearn.search.FCMBased.lingam.utils", "make_prior_knowledge"),
    "remove_effect": ("tbci.causallearn.search.FCMBased.lingam.utils", "remove_effect"),
    "make_dot": ("tbci.causallearn.search.FCMBased.lingam.utils", "make_dot"),
    "predict_adaptive_lasso": ("tbci.causallearn.search.FCMBased.lingam.utils", "predict_adaptive_lasso"),
    "get_sink_variables": ("tbci.causallearn.search.FCMBased.lingam.utils", "get_sink_variables"),
    "get_exo_variables": ("tbci.causallearn.search.FCMBased.lingam.utils", "get_exo_variables"),
    "get_kernel_width": ("tbci.causallearn.search.FCMBased.lingam.hsic", "get_kernel_width"),
    "get_gram_matrix": ("tbci.causallearn.search.FCMBased.lingam.hsic", "get_gram_matrix"),
    "hsic_teststat": ("tbci.causallearn.search.FCMBased.lingam.hsic", "hsic_teststat"),
    "hsic_test_gamma": ("tbci.causallearn.search.FCMBased.lingam.hsic", "hsic_test_gamma"),
    "do_an_experiment": ("tbci.causallearn.search.FCMBased.lingam.CAMUV", "do_an_experiment"),
    "get_neighborhoods": ("tbci.causallearn.search.FCMBased.lingam.CAMUV", "get_neighborhoods"),
    "find_parents": ("tbci.causallearn.search.FCMBased.lingam.CAMUV", "find_parents"),
    "get_residuals_matrix": ("tbci.causallearn.search.FCMBased.lingam.CAMUV", "get_residuals_matrix"),
    "get_child": ("tbci.causallearn.search.FCMBased.lingam.CAMUV", "get_child"),
    "check_independence_withou_K": ("tbci.causallearn.search.FCMBased.lingam.CAMUV", "check_independence_withou_K"),
    "check_identified_causality": ("tbci.causallearn.search.FCMBased.lingam.CAMUV", "check_identified_causality"),
    "check_correlation": ("tbci.causallearn.search.FCMBased.lingam.CAMUV", "check_correlation"),
    "get_residual": ("tbci.causallearn.search.FCMBased.lingam.CAMUV", "get_residual"),
    "create_data_for_evaluation": ("tbci.causallearn.search.FCMBased.lingam.CAMUV", "create_data_for_evaluation"),
    "hsic_gam": ("tbci.causallearn.search.FCMBased.lingam.hsic2", "hsic_gam"),

    # Hidden causal discovery and Granger causality
    "Granger": ("tbci.causallearn.search.Granger.Granger", "Granger"),
    "GIN": ("tbci.causallearn.search.HiddenCausal.GIN.GIN", "GIN"),
    "GIN_MI": ("tbci.causallearn.search.HiddenCausal.GIN.GIN", "GIN_MI"),
    "fisher_test": ("tbci.causallearn.search.HiddenCausal.GIN.GIN", "fisher_test"),
    "cal_e_with_gin": ("tbci.causallearn.search.HiddenCausal.GIN.GIN", "cal_e_with_gin"),
    "cal_dep_for_gin": ("tbci.causallearn.search.HiddenCausal.GIN.GIN", "cal_dep_for_gin"),
    "find_root": ("tbci.causallearn.search.HiddenCausal.GIN.GIN", "find_root"),
    "merge_overlaping_cluster": ("tbci.causallearn.search.HiddenCausal.GIN.GIN", "merge_overlaping_cluster"),
    "array_split": ("tbci.causallearn.search.HiddenCausal.GIN.GIN", "array_split"),
    "RLCD": ("tbci.causallearn.search.HiddenCausal.RLCD", "RLCD"),
    "Chi2RankTest": ("tbci.causallearn.search.HiddenCausal.RLCD", "Chi2RankTest"),
    "CovRank": ("tbci.causallearn.search.HiddenCausal.RLCD.PC_CovRank", "CovRank"),
    "pc_true_cov_rank": ("tbci.causallearn.search.HiddenCausal.RLCD.PC_CovRank", "pc_true_cov_rank"),
    "pc_alg_true_cov_rank": ("tbci.causallearn.search.HiddenCausal.RLCD.PC_CovRank", "pc_alg_true_cov_rank"),
    "pc_cov_rank": ("tbci.causallearn.search.HiddenCausal.RLCD.PC_CovRank", "pc_cov_rank"),
    "pc_alg_cov_rank": ("tbci.causallearn.search.HiddenCausal.RLCD.PC_CovRank", "pc_alg_cov_rank"),
    "fci_true_cov_rank": ("tbci.causallearn.search.HiddenCausal.RLCD.FCI_CovRank", "fci_true_cov_rank"),
    "fci_cov_rank": ("tbci.causallearn.search.HiddenCausal.RLCD.FCI_CovRank", "fci_cov_rank"),
    "LatentGroups": ("tbci.causallearn.search.HiddenCausal.RLCD.LatentGroups", "LatentGroups"),
    "pruneGraph": ("tbci.causallearn.search.HiddenCausal.RLCD.LatentGroups", "pruneGraph"),
    "getLfromLatentGroups": ("tbci.causallearn.search.HiddenCausal.RLCD.LatentGroups", "getLfromLatentGroups"),
    "Cover": ("tbci.causallearn.search.HiddenCausal.RLCD.Cover", "Cover"),
    "DSU": ("tbci.causallearn.search.HiddenCausal.RLCD.DSU", "DSU"),

    # Conditional independence tests and kernels
    "CIT": ("tbci.causallearn.utils.cit", "CIT"),
    "CIT_Base": ("tbci.causallearn.utils.cit", "CIT_Base"),
    "FisherZ": ("tbci.causallearn.utils.cit", "FisherZ"),
    "KCI": ("tbci.causallearn.utils.cit", "KCI"),
    "FastKCI": ("tbci.causallearn.utils.cit", "FastKCI"),
    "RCIT": ("tbci.causallearn.utils.cit", "RCIT"),
    "Chisq_or_Gsq": ("tbci.causallearn.utils.cit", "Chisq_or_Gsq"),
    "MV_FisherZ": ("tbci.causallearn.utils.cit", "MV_FisherZ"),
    "MC_FisherZ": ("tbci.causallearn.utils.cit", "MC_FisherZ"),
    "D_Separation": ("tbci.causallearn.utils.cit", "D_Separation"),
    "register_ci_test": ("tbci.causallearn.utils.cit", "register_ci_test"),
    "KCI_UInd": ("tbci.causallearn.utils.KCI.KCI", "KCI_UInd"),
    "KCI_CInd": ("tbci.causallearn.utils.KCI.KCI", "KCI_CInd"),
    "FastKCI_CInd": ("tbci.causallearn.utils.FastKCI.FastKCI", "FastKCI_CInd"),
    "FastKCI_UInd": ("tbci.causallearn.utils.FastKCI.FastKCI", "FastKCI_UInd"),
    "RIT": ("tbci.causallearn.utils.RCIT.RCIT", "RIT"),
    "GaussianKernel": ("tbci.causallearn.utils.KCI.GaussianKernel", "GaussianKernel"),
    "LinearKernel": ("tbci.causallearn.utils.KCI.LinearKernel", "LinearKernel"),
    "PolynomialKernel": ("tbci.causallearn.utils.KCI.PolynomialKernel", "PolynomialKernel"),
    "Kernel": ("tbci.causallearn.utils.KCI.Kernel", "Kernel"),

    # Graph classes and graph utilities
    "GeneralGraph": ("tbci.causallearn.graph.GeneralGraph", "GeneralGraph"),
    "Dag": ("tbci.causallearn.graph.Dag", "Dag"),
    "Graph": ("tbci.causallearn.graph.Graph", "Graph"),
    "CausalGraph": ("tbci.causallearn.graph.GraphClass", "CausalGraph"),
    "GraphNode": ("tbci.causallearn.graph.GraphNode", "GraphNode"),
    "Node": ("tbci.causallearn.graph.Node", "Node"),
    "Edge": ("tbci.causallearn.graph.Edge", "Edge"),
    "Edges": ("tbci.causallearn.graph.Edges", "Edges"),
    "Endpoint": ("tbci.causallearn.graph.Endpoint", "Endpoint"),
    "NodeType": ("tbci.causallearn.graph.NodeType", "NodeType"),
    "NodeVariableType": ("tbci.causallearn.graph.NodeVariableType", "NodeVariableType"),
    "SHD": ("tbci.causallearn.graph.SHD", "SHD"),
    "AdjacencyConfusion": ("tbci.causallearn.graph.AdjacencyConfusion", "AdjacencyConfusion"),
    "ArrowConfusion": ("tbci.causallearn.graph.ArrowConfusion", "ArrowConfusion"),
    "GraphUtils": ("tbci.causallearn.utils.GraphUtils", "GraphUtils"),
    "dag2cpdag": ("tbci.causallearn.utils.DAG2CPDAG", "dag2cpdag"),
    "dag2pag": ("tbci.causallearn.utils.DAG2PAG", "dag2pag"),
    "pdag2dag": ("tbci.causallearn.utils.PDAG2DAG", "pdag2dag"),
    "check2": ("tbci.causallearn.utils.PDAG2DAG", "check2"),
    "is_fully_directed": ("tbci.causallearn.graph.Dag", "is_fully_directed"),
    "is_endpoint": ("tbci.causallearn.graph.Dag", "is_endpoint"),
    "mod_endpoint": ("tbci.causallearn.graph.Dag", "mod_endpoint"),
    "fas": ("tbci.causallearn.utils.FAS", "fas"),
    "skeleton_discovery": ("tbci.causallearn.utils.PCUtils.SkeletonDiscovery", "skeleton_discovery"),
    "uc_sepset": ("tbci.causallearn.utils.PCUtils.UCSepset", "uc_sepset"),
    "maxp": ("tbci.causallearn.utils.PCUtils.UCSepset", "maxp"),
    "definite_maxp": ("tbci.causallearn.utils.PCUtils.UCSepset", "definite_maxp"),
    "meek": ("tbci.causallearn.utils.PCUtils.Meek", "meek"),
    "definite_meek": ("tbci.causallearn.utils.PCUtils.Meek", "definite_meek"),
    "orient_by_background_knowledge": ("tbci.causallearn.utils.PCUtils.BackgroundKnowledgeOrientUtils", "orient_by_background_knowledge"),
    "BackgroundKnowledge": ("tbci.causallearn.utils.PCUtils.BackgroundKnowledge", "BackgroundKnowledge"),
    "iamb_markov_network": ("tbci.causallearn.utils.MarkovNetwork.iamb", "iamb_markov_network"),
    "iamb": ("tbci.causallearn.utils.MarkovNetwork.iamb", "iamb"),
    "mec_check": ("tbci.causallearn.utils.MECCheck", "mec_check"),
    "load_dataset": ("tbci.causallearn.utils.Dataset", "load_dataset"),
    "txt2generalgraph": ("tbci.causallearn.utils.TXT2GeneralGraph", "txt2generalgraph"),
    "to_endpoint": ("tbci.causallearn.utils.TXT2GeneralGraph", "to_endpoint"),
    "plot_time_series": ("tbci.causallearn.utils.TimeseriesVisualization", "plot_time_series"),
    "ChoiceGenerator": ("tbci.causallearn.utils.ChoiceGenerator", "ChoiceGenerator"),
    "DepthChoiceGenerator": ("tbci.causallearn.utils.DepthChoiceGenerator", "DepthChoiceGenerator"),
    "PriorityQueue": ("tbci.causallearn.utils.PriorityQueue", "PriorityQueue"),

    # Scoring functions
    "local_score_BIC": ("tbci.causallearn.score.LocalScoreFunction", "local_score_BIC"),
    "local_score_BIC_from_cov": ("tbci.causallearn.score.LocalScoreFunction", "local_score_BIC_from_cov"),
    "local_score_BDeu": ("tbci.causallearn.score.LocalScoreFunction", "local_score_BDeu"),
    "local_score_cv_general": ("tbci.causallearn.score.LocalScoreFunction", "local_score_cv_general"),
    "local_score_cv_multi": ("tbci.causallearn.score.LocalScoreFunction", "local_score_cv_multi"),
    "local_score_marginal_general": ("tbci.causallearn.score.LocalScoreFunction", "local_score_marginal_general"),
    "local_score_marginal_multi": ("tbci.causallearn.score.LocalScoreFunction", "local_score_marginal_multi"),
    "LocalScoreClass": ("tbci.causallearn.score.LocalScoreFunctionClass", "LocalScoreClass"),

    # Additional PC and GES helpers
    "dag2pattern": ("tbci.causallearn.utils.PCUtils.Helper", "dag2pattern"),
    "adjmat2digraph": ("tbci.causallearn.utils.PCUtils.Helper", "adjmat2digraph"),
    "is_dsep": ("tbci.causallearn.utils.PCUtils.Helper", "is_dsep"),
    "tetrad2adjmat": ("tbci.causallearn.utils.PCUtils.Helper", "tetrad2adjmat"),
    "adjmat2tetrad": ("tbci.causallearn.utils.PCUtils.Helper", "adjmat2tetrad"),
    "draw_graph": ("tbci.causallearn.utils.PCUtils.Helper", "draw_graph"),
    "precompute_graph_info": ("tbci.causallearn.utils.GESUtils", "precompute_graph_info"),
    "insert_vc2_fast": ("tbci.causallearn.utils.GESUtils", "insert_vc2_fast"),
    "insert_changed_score_fast": ("tbci.causallearn.utils.GESUtils", "insert_changed_score_fast"),
    "delete_changed_score_fast": ("tbci.causallearn.utils.GESUtils", "delete_changed_score_fast"),
    "check_clique_fast": ("tbci.causallearn.utils.GESUtils", "check_clique_fast"),
}

__all__ = sorted(set(_EXPORTS) | set(_MODULE_SHORTCUTS))


def __getattr__(name):
    module_name = _MODULE_SHORTCUTS.get(name)
    if module_name is not None:
        value = importlib.import_module(module_name)
        globals()[name] = value
        return value
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    module_name, attribute = target
    value = getattr(importlib.import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))