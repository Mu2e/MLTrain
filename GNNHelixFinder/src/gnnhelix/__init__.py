"""gnnhelix: training, evaluation and weight export of the GNN helix finder for the Mu2e trigger.

Modules
-------
io        read ``GNNHelixDump`` ntuples (TTree ``gnnhelix/events``) and yield one sample per TZ time cluster
truth     trackable-particle definition, categories, node / edge labels
graph     per-time-cluster graph construction (nodes, edges, features) and timing helper
models    plain-torch Interaction Network, batching, checkpoints
tracking  edge scores -> candidates (union-find) -> circle + phi-z seed fit
metrics   candidate-to-truth matching, efficiency / fake / duplicate / residual summaries
toy       toy event generator writing the exact ``GNNHelixDump`` schema

All geometry in detector coordinates (mm, ns, MeV/c), Bz = 1 T.
"""
__version__ = "0.1"
