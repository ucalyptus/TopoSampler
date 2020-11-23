import absl.logging
import functools
import numpy as np
import sys
import torch
sys.path.append("../ripser-plusplus")
import ripserpp


class TopoSigNoise(torch.nn.Module):
  """Topological signature."""

  def __init__(self, sort_selected=False, use_cycles=False,
               match_edges="random", dimension=[0, 1], weights=[0.2, 1.5]):
    """Topological signature computation.
    Args:
        p: Order of norm used for distance computation
        use_cycles: Flag to indicate whether cycles should be used
            or not.
    """
    super(TopoSigNoise, self).__init__()
    self.use_cycles = use_cycles
    self.match_edges = match_edges
    self.h0_weight = weights[0]
    self.h1_weight = weights[1]
    self.dimension = dimension
    self.signature_calculator = functools.partial(
        ripserpp.vietoris_rips_filteration,
        dimension=max(dimension),
        verbose=False)

  def _get_pairings(self, distances):
    pairs = self.signature_calculator(
        distances.detach().cpu().numpy())
    pairs_0 = pairs[np.where(pairs[:, 0] == 0)]
    pairs_0 = pairs_0[:, 3:-1].astype(np.int32)
    pairs_1 = pairs[np.where(pairs[:, 0] == 1)]
    pairs_1 = pairs_1[:, 2:].astype(np.int32)
    return pairs_0, pairs_1

  def _select_distances_from_pairs(self, distance_matrix, pairs):
    # Split 0th order and 1st order features (edges and cycles)
    pairs_0, pairs_1 = pairs
    selected_distances = distance_matrix[(pairs_0[:, 0], pairs_0[:, 1])]

    if self.use_cycles:
      edges_1 = distance_matrix[(pairs_1[:, 0], pairs_1[:, 1])]
      edges_2 = distance_matrix[(pairs_1[:, 2], pairs_1[:, 3])]
      edge_differences = edges_2 - edges_1

      selected_distances = torch.cat(
          (selected_distances, edge_differences))

    return selected_distances

  @staticmethod
  def calcdistmat(cloud):
    return torch.norm(cloud[:, None] - cloud, dim=2, p=2)

  @staticmethod
  def sig_error(signature1, signature2):
    """Compute distance between two topological signatures."""
    return ((signature1 - signature2)**2).sum(dim=-1)

  @staticmethod
  def _count_matching_pairs(pairs1, pairs2):
    def to_set(array):
      return set(tuple(elements) for elements in array)
    return float(len(to_set(pairs1).intersection(to_set(pairs2))))

  @staticmethod
  def _get_nonzero_cycles(pairs):
    all_indices_equal = np.sum(pairs[:, [0]] == pairs[:, 1:], axis=-1) == 3
    return np.sum(np.logical_not(all_indices_equal))

  # pylint: disable=W0221
  def forward(self, distances1, distances2):
    """Return topological distance of two pairwise distance matrices.
    Args:
        distances1: Distance matrix in space 1
        distances2: Distance matrix in space 2
    Returns:
        distance, dict(additional outputs)
    """
    pairs1 = self._get_pairings(distances1)
    pairs2 = self._get_pairings(distances2)

 #        distance_components = {
 #            'metrics.matched_pairs_0D': self._count_matching_pairs(
 #                pairs1[0], pairs2[0])
 #       }
    # Also count matched cycles if present
#        if self.use_cycles:
#            distance_components['metrics.matched_pairs_1D'] = \
#                self._count_matching_pairs(pairs1[1], pairs2[1])
#            nonzero_cycles_1 = self._get_nonzero_cycles(pairs1[1])
#            nonzero_cycles_2 = self._get_nonzero_cycles(pairs2[1])
#            distance_components['metrics.non_zero_cycles_1'] = nonzero_cycles_1
#            distance_components['metrics.non_zero_cycles_2'] = nonzero_cycles_2

    if self.match_edges is None:
      sig1 = self._select_distances_from_pairs(distances1, pairs1)
      sig2 = self._select_distances_from_pairs(distances2, pairs2)
      distance = self.sig_error(sig1, sig2)

    elif self.match_edges == 'symmetric':
      sig1 = self._select_distances_from_pairs(distances1, pairs1)
      sig2 = self._select_distances_from_pairs(distances2, pairs2)
      # Selected pairs of 1 on distances of 2 and vice versa
      sig1_2 = self._select_distances_from_pairs(distances2, pairs1)
      sig2_1 = self._select_distances_from_pairs(distances1, pairs2)

      distance1_2 = self.sig_error(sig1, sig1_2)
      distance2_1 = self.sig_error(sig2, sig2_1)

#            distance_components['metrics.distance1-2'] = distance1_2
#            distance_components['metrics.distance2-1'] = distance2_1

      distance = distance1_2 + distance2_1

    elif self.match_edges == 'random':
      # Create random selection in oder to verify if what we are seeing
      # is the topological constraint or an implicit latent space prior
      # for compactness
      n_instances = len(pairs1[0])
      pairs1 = torch.cat([
          torch.randperm(n_instances)[:, None],
          torch.randperm(n_instances)[:, None]
      ], dim=1)
      pairs2 = torch.cat([
          torch.randperm(n_instances)[:, None],
          torch.randperm(n_instances)[:, None]
      ], dim=1)

      sig1_1 = self._select_distances_from_pairs(
          distances1, (pairs1, None))
      sig1_2 = self._select_distances_from_pairs(
          distances2, (pairs1, None))

      sig2_2 = self._select_distances_from_pairs(
          distances2, (pairs2, None))
      sig2_1 = self._select_distances_from_pairs(
          distances1, (pairs2, None))

      distance1_2 = self.sig_error(sig1_1, sig1_2)
      distance2_1 = self.sig_error(sig2_1, sig2_2)
#            distance_components['metrics.distance1-2'] = distance1_2
#            distance_components['metrics.distance2-1'] = distance2_1

      distance = distance1_2 + distance2_1

    return distance  # , distance_components


# class TopologicalSignatureDistance(torch.nn.Module):
#     """Topological signature."""
#
#     def __init__(self, sort_selected=False, use_cycles=False,
#                  match_edges="random", dimension=[0, 1], weights=[0.2, 1.5]):
#         """Topological signature computation.
#         Args:
#             p: Order of norm used for distance computation
#             use_cycles: Flag to indicate whether cycles should be used
#                 or not.
#         """
#         super(TopologicalSignatureDistance, self).__init__()
#         self.use_cycles = use_cycles
#         self.match_edges = match_edges
#         self.h0_weight = weights[0]
#         self.h1_weight = weights[1]
#         self.dimension = dimension
#         self.signature_calculator = functools.partial(
#             ripserpp.vietoris_rips_filteration,
#             dimension=max(dimension),
#             verbose=False)
#
#     def _get_pairings(self, distances):
#         pairs = self.signature_calculator(
#             distances.detach().cpu().numpy())
#         pairs_0 = pairs[np.where(pairs[:, 0] == 0)]
#         pairs_0 = pairs_0[:, 3:-1].astype(np.int32)
#         pairs_1 = pairs[np.where(pairs[:, 0] == 1)]
#         pairs_1 = pairs_1[:, 2:].astype(np.int32)
#         return pairs_0, pairs_1
#
# #    def _get_pairings(self, distances):
# #        pairs = self.signature_calculator(
# #            distances.detach().cpu().numpy())
# #        pairs_0 = pairs[np.where(pairs[:, 0] == 0)]
# #        pairs_0 = pairs_0[:, 1:-1]
# #        pairs_1 = pairs[np.where(pairs[:, 0] == 1)]
# #        pairs_1 = pairs_1[:, 1:]
# #        return pairs_0, pairs_1
#
#     def _select_distances_from_pairs(self, distance_matrix, pairs):
#         # Split 0th order and 1st order features (edges and cycles)
#         pairs_0, pairs_1 = pairs
#         selected_distances = None
#         if pairs_0 is not None:
#           selected_distances = distance_matrix[(pairs_0[:, 0], pairs_0[:, 1])]
#
#         if self.use_cycles and pairs_1 is not None:
#             edges_1 = distance_matrix[(pairs_1[:, 0], pairs_1[:, 1])]
#             edges_2 = distance_matrix[(pairs_1[:, 2], pairs_1[:, 3])]
#             edge_differences = edges_2 - edges_1
#             if selected_distances is not None:
#               selected_distances = torch.cat(
#                   (selected_distances, edge_differences))
#             else:
#               selected_distances = edge_differences
#         return selected_distances
#
#     @staticmethod
#     def calcdistmat(cloud):
#         return torch.norm(cloud[:, None] - cloud, dim=2, p=2)
#
#     @staticmethod
#     def sig_error(signature1, signature2):
#         """Compute distance between two topological signatures."""
#         return ((signature1 - signature2)**2).sum(dim=-1)
#
#     @staticmethod
#     def _count_matching_pairs(pairs1, pairs2):
#         def to_set(array):
#             return set(tuple(elements) for elements in array)
#         return float(len(to_set(pairs1).intersection(to_set(pairs2))))
#
#     @staticmethod
#     def _get_nonzero_cycles(pairs):
#         all_indices_equal = np.sum(pairs[:, [0]] == pairs[:, 1:], axis=-1) == 3
#         return np.sum(np.logical_not(all_indices_equal))
#
#     # pylint: disable=W0221
#     def forward(self, distances1, distances2):
#         """Return topological distance of two pairwise distance matrices.
#         Args:
#             distances1: Distance matrix in space 1
#             distances2: Distance matrix in space 2
#         Returns:
#             distance, dict(additional outputs)
#         """
#         pairs1 = self._get_pairings(distances1)
#         pairs2 = self._get_pairings(distances2)
#
# #        distance_components = {
# #            'metrics.matched_pairs_0D': self._count_matching_pairs(
# #                pairs1[0], pairs2[0])
# #        }
# #        # Also count matched cycles if present
# #        if self.use_cycles:
# #            distance_components['metrics.matched_pairs_1D'] = \
# #                self._count_matching_pairs(pairs1[1], pairs2[1])
# #            nonzero_cycles_1 = self._get_nonzero_cycles(pairs1[1])
# #            nonzero_cycles_2 = self._get_nonzero_cycles(pairs2[1])
# #            distance_components['metrics.non_zero_cycles_1'] = nonzero_cycles_1
# #            distance_components['metrics.non_zero_cycles_2'] = nonzero_cycles_2
#
#         if self.match_edges is None:
#             sig1 = self._select_distances_from_pairs(distances1, pairs1).sum()
#             sig2 = self._select_distances_from_pairs(distances2, pairs2).sum()
#             distance = self.sig_error(sig1, sig2)
#
#         elif self.match_edges == 'symmetric':
#             sig1 = self._select_distances_from_pairs(distances1, pairs1)
#             sig2 = self._select_distances_from_pairs(distances2, pairs2)
#             # Selected pairs of 1 on distances of 2 and vice versa
#             sig1_2 = self._select_distances_from_pairs(distances2, pairs1)
#             sig2_1 = self._select_distances_from_pairs(distances1, pairs2)
#
#             distance1_2 = self.sig_error(sig1, sig1_2)
#             distance2_1 = self.sig_error(sig2, sig2_1)
#
# #            distance_components['metrics.distance1-2'] = distance1_2
# #            distance_components['metrics.distance2-1'] = distance2_1
#
#             distance = distance1_2 + distance2_1
#
#         elif self.match_edges == 'random':
#             # Create random selection in oder to verify if what we are seeing
#             # is the topological constraint or an implicit latent space prior
#             # for compactness
#             distance = 0
#             if 0 in self.dimension:
#               n_instances = min(len(pairs1[0]), len(pairs2[0]))
#               pairs1 = torch.cat([
#                   torch.randperm(n_instances)[:, None],
#                   torch.randperm(n_instances)[:, None]
#               ], dim=1)
#               pairs2 = torch.cat([
#                   torch.randperm(n_instances)[:, None],
#                   torch.randperm(n_instances)[:, None]
#               ], dim=1)
#
#               sig1_1 = self._select_distances_from_pairs(
#                   distances1, (pairs1, None))
#               sig1_2 = self._select_distances_from_pairs(
#                   distances2, (pairs1, None))
#
#               sig2_2 = self._select_distances_from_pairs(
#                   distances2, (pairs2, None))
#               sig2_1 = self._select_distances_from_pairs(
#                   distances1, (pairs2, None))
#
#               distance1_2 = self.sig_error(sig1_1, sig1_2)
#               distance2_1 = self.sig_error(sig2_1, sig2_2)
# #              distance_components['metrics.distance1-2'] = distance1_2
# #              distance_components['metrics.distance2-1'] = distance2_1
#
#               distance += self.h0_weight * (distance1_2 + distance2_1)
#
#             if 1 in self.dimension:
#               n_instances = min(len(pairs2[1]), len(pairs1[1]))
#               pairs1 = torch.cat([
#                   torch.randperm(n_instances)[:, None],
#                   torch.randperm(n_instances)[:, None],
#                   torch.randperm(n_instances)[:, None],
#                   torch.randperm(n_instances)[:, None]
#               ], dim=1)
#               pairs2 = torch.cat([
#                   torch.randperm(n_instances)[:, None],
#                   torch.randperm(n_instances)[:, None],
#                   torch.randperm(n_instances)[:, None],
#                   torch.randperm(n_instances)[:, None]
#               ], dim=1)
#
#               sig1_1 = self._select_distances_from_pairs(
#                   distances1, (None, pairs1))
#               sig1_2 = self._select_distances_from_pairs(
#                   distances2, (None, pairs1))
#
#               sig2_2 = self._select_distances_from_pairs(
#                   distances2, ( None, pairs2))
#               sig2_1 = self._select_distances_from_pairs(
#                   distances1, (None, pairs2))
#               distance1_2 = self.sig_error(sig1_1, sig1_2)
#               distance2_1 = self.sig_error(sig2_1, sig2_2)
#               distance += self.h1_weight * (distance1_2 + distance2_1)
#
#
#
#         return distance #, distance_components
#
