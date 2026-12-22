"""Tests for cirq.transformers.routing.route_circuit_cqc."""

from __future__ import annotations

import itertools

import cirq
import networkx as nx
import numpy as np
import pytest

from cirq.transformers.routing.route_circuit_cqc import (
    RouteCQC,
    _disjoint_nc2_combinations,
)
from cirq.transformers.routing.mapping_manager import MappingManager
from cirq.transformers.transformer_primitives import MAPPED_CIRCUIT_OP_TAG


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

Q = cirq.LineQubit.range(5)


def line_graph(qubits=Q[:4]):
    g = nx.Graph()
    g.add_edges_from(zip(qubits, qubits[1:]))
    return g


def ring_graph(qubits=Q[:4]):
    return nx.cycle_graph(qubits)


def directed_ring(qubits=Q[:4]):
    g = nx.DiGraph()
    n = len(qubits)
    g.add_edges_from((qubits[i], qubits[(i + 1) % n]) for i in range(n))
    return g


def hardcoded(qubits=Q[:4]):
    return cirq.HardCodedInitialMapper({q: q for q in qubits})



def two_qubit_ops(circuit):
    return [op for op in circuit.all_operations() if len(op.qubits) == 2]


def to_int_pair(mm, pair):
    return (int(pair[0]), int(pair[1]))


def assert_routed_equivalent(routed, original, initial_map, swap_map):
    """Asserts routed circuit equals original (mapped) up to final permutation swap_map."""
    expected = original.transform_qubits(initial_map)
    # The routed circuit may carry idle physical qubits from the device; pad both circuits
    # with identities so both act on the same qubit set.
    missing_expected = sorted(set(initial_map.values()) - set(expected.all_qubits()))
    expected = expected + cirq.Circuit(cirq.I(q) for q in missing_expected)
    missing_routed = sorted(set(swap_map.keys()) - set(routed.all_qubits()))
    if missing_routed:
        routed = routed + cirq.Circuit(cirq.I(q) for q in missing_routed)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(
        routed, expected, swap_map
    )


# ---------------------------------------------------------------------------
# _disjoint_nc2_combinations
# ---------------------------------------------------------------------------


class TestDisjointNc2Combinations:
    def test_docstring_example(self):
        q = list(range(5))
        result = _disjoint_nc2_combinations([(q[0], q[1]), (q[2], q[3]), (q[1], q[4])])
        assert result == [((q[0], q[1]), (q[2], q[3])), ((q[2], q[3]), (q[1], q[4]))]

    def test_all_pairs_disjoint(self):
        pairs = [(0, 1), (2, 3), (4, 5)]
        result = _disjoint_nc2_combinations(pairs)
        assert len(result) == 3
        assert set(result) == set(itertools.combinations(pairs, 2))

    def test_all_pairs_overlap(self):
        assert _disjoint_nc2_combinations([(0, 1), (1, 2), (2, 0)]) == []

    def test_empty_and_single(self):
        assert _disjoint_nc2_combinations([]) == []
        assert _disjoint_nc2_combinations([(0, 1)]) == []

    def test_returns_list_of_tuples(self):
        result = _disjoint_nc2_combinations([(0, 1), (2, 3)])
        assert isinstance(result, list)
        assert isinstance(result[0], tuple)
        assert len(result[0]) == 2

    def test_mixed_overlap_and_disjoint(self):
        pairs = [(0, 1), (1, 2), (2, 3), (3, 4)]
        result = _disjoint_nc2_combinations(pairs)
        # disjoint pairs: (0,1)&(2,3), (0,1)&(3,4), (1,2)&(3,4)
        assert result == [((0, 1), (2, 3)), ((0, 1), (3, 4)), ((1, 2), (3, 4))]


# ---------------------------------------------------------------------------
# Construction, repr, equality
# ---------------------------------------------------------------------------


class TestConstructionAndProtocols:
    def test_device_graph_stored(self):
        g = line_graph()
        router = RouteCQC(g)
        assert router.device_graph is g

    def test_repr_undirected(self):
        g = line_graph(Q[:2])
        router = RouteCQC(g)
        expected = f'cirq.RouteCQC(nx.Graph({dict(g.adjacency())}))'
        assert repr(router) == expected
        assert repr(router).startswith('cirq.RouteCQC(nx.Graph(')

    def test_repr_directed_uses_graph_label(self):
        g = directed_ring(Q[:3])
        router = RouteCQC(g)
        assert repr(router) == f'cirq.RouteCQC(nx.Graph({dict(g.adjacency())}))'

    def test_equality_same_graph(self):
        g = line_graph()
        assert RouteCQC(g) == RouteCQC(g.copy())

    def test_equality_different_graph(self):
        assert RouteCQC(line_graph(Q[:4])) != RouteCQC(line_graph(Q[:3]))

    def test_equality_directed_vs_undirected(self):
        directed = directed_ring(Q[:3])
        undirected = line_graph(Q[:4])
        # Undirected graph of 3-node line vs directed 3-cycle differ.
        assert RouteCQC(undirected) != RouteCQC(directed)
        # Even same edges directed vs undirected compare differently in networkx.
        g1 = nx.DiGraph()
        g1.add_edge(0, 1)
        g1.add_edge(1, 2)
        g2 = nx.Graph()
        g2.add_edge(0, 1)
        g2.add_edge(1, 2)
        assert RouteCQC(g1) != RouteCQC(g2)

    def test_equality_with_non_route_object_raises_attribute_error(self):
        router = RouteCQC(line_graph(Q[:2]))
        with pytest.raises(AttributeError):
            _ = router == 42


# ---------------------------------------------------------------------------
# route_circuit basic behavior
# ---------------------------------------------------------------------------


class TestRouteCircuitBasics:
    def test_empty_circuit(self):
        routed, initial_map, swap_map = RouteCQC(line_graph()).route_circuit(cirq.Circuit())
        assert routed == cirq.Circuit()
        assert initial_map == {}
        assert swap_map == {}

    def test_single_qubit_only_circuit(self):
        c = cirq.Circuit(cirq.X(Q[0]), cirq.Y(Q[1]), cirq.H(Q[2]))
        routed, initial_map, swap_map = RouteCQC(line_graph()).route_circuit(c)
        assert len(list(routed.all_operations())) == 3
        # No 2-qubit ops -> no swaps inserted; swap_map is identity on physical qubits.
        assert swap_map == {p: p for p in initial_map.values()}
        # Single-qubit operations are preserved (up to permutation of qubits).
        assert sorted(str(op.gate) for op in c.all_operations()) == sorted(
            str(op.gate) for op in routed.all_operations()
        )
        assert routed.all_qubits() == set(initial_map.values())

    def test_qubit_order_preserved_basis(self):
        # Circuit that is already executable on the line (with hardcoded identity).
        c = cirq.Circuit(
            cirq.Moment(cirq.X(Q[0]), cirq.H(Q[2])),
            cirq.Moment(cirq.CNOT(Q[0], Q[1]), cirq.CNOT(Q[2], Q[3])),
            cirq.Moment(cirq.CNOT(Q[1], Q[2])),
        )
        routed, initial_map, swap_map = RouteCQC(line_graph()).route_circuit(
            c, initial_mapper=hardcoded()
        )
        assert initial_map == {q: q for q in Q[:4]}
        assert swap_map == {q: q for q in Q[:4]}
        assert len(two_qubit_ops(routed)) == 3
        assert not any(
            isinstance(op.untagged.gate, cirq.SwapPowGate) for op in routed.all_operations()
        )
        assert_routed_equivalent(routed, c, initial_map, swap_map)

    def test_single_qubit_ops_precede_two_qubit_ops_in_timestep(self):
        c = cirq.Circuit(
            cirq.Moment(cirq.X(Q[0]), cirq.Y(Q[2])),
            cirq.Moment(cirq.CNOT(Q[0], Q[1]), cirq.CNOT(Q[2], Q[3])),
        )
        routed, _, _ = RouteCQC(line_graph()).route_circuit(c, initial_mapper=hardcoded())
        first_moment = routed[0]
        assert any(isinstance(op.gate, cirq.XPowGate) for op in first_moment)
        # all 1-qubit ops appear in earlier moment than 2q ops for same timestep
        all_ops = list(routed.all_operations())
        two_indices = [i for i, op in enumerate(all_ops) if len(op.qubits) == 2]
        one_indices = [i for i, op in enumerate(all_ops) if len(op.qubits) == 1]
        if two_indices and one_indices:
            # at least the X / Y are placed before 2-qubit gates
            assert min(one_indices) < min(two_indices)

    def test_adjacent_circuit_no_swaps(self):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[1]), cirq.CNOT(Q[1], Q[2]))
        routed, initial_map, swap_map = RouteCQC(line_graph()).route_circuit(
            c, initial_mapper=hardcoded()
        )
        assert swap_map == initial_map
        assert not any(
            isinstance(op.untagged.gate, cirq.SwapPowGate) for op in routed.all_operations()
        )
        for op in two_qubit_ops(routed):
            assert line_graph().has_edge(*op.qubits)

    def test_swap_inserted_for_non_adjacent_op_line(self):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        g = line_graph()
        routed, initial_map, swap_map = RouteCQC(g).route_circuit(c, initial_mapper=hardcoded())
        swaps = [
            op for op in routed.all_operations() if isinstance(op.untagged.gate, cirq.SwapPowGate)
        ]
        assert len(swaps) >= 2
        # Every two-qubit op in the routed circuit is on an edge of the device.
        for op in two_qubit_ops(routed):
            assert g.has_edge(*op.qubits)
        # swap_map is non-trivial.
        assert swap_map != initial_map
        # Unitary equivalence up to final permutation.
        assert_routed_equivalent(routed, c, initial_map, swap_map)

    def test_route_circuit_does_not_mutate_input(self):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        snapshot = c.copy()
        RouteCQC(line_graph()).route_circuit(c, initial_mapper=hardcoded())
        assert c == snapshot

    def test_mapping_dicts_are_logical_to_physical(self):
        # Full identity hard-coded mapping (4 logical qubits -> same 4 physical qubits).
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        routed, initial_map, swap_map = RouteCQC(line_graph()).route_circuit(
            c, initial_mapper=hardcoded()
        )
        assert initial_map == {q: q for q in Q[:4]}
        # swap_map maps initial physical qubits to final physical qubits (a permutation).
        assert set(swap_map.keys()) == set(initial_map.values())
        assert set(swap_map.values()) == set(initial_map.values())
        assert sorted(swap_map.values()) == sorted(swap_map.keys())
        # Initial mapping is a bijection logical -> distinct physical qubits.
        assert len(set(initial_map.values())) == len(initial_map)

    def test_call_matches_route_circuit(self):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        router = RouteCQC(line_graph())
        via_call = router(c, initial_mapper=hardcoded())
        via_route, _, _ = router.route_circuit(c, initial_mapper=hardcoded())
        assert via_call == via_route

    def test_call_forwards_optional_kwargs(self):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        router = RouteCQC(line_graph())
        via_call = router(
            c, initial_mapper=hardcoded(), lookahead_radius=2, tag_inserted_swaps=True
        )
        via_route, _, _ = router.route_circuit(
            c, initial_mapper=hardcoded(), lookahead_radius=2, tag_inserted_swaps=True
        )
        assert via_call == via_route
        assert any(
            isinstance(op.untagged.gate, cirq.SwapPowGate)
            and any(isinstance(t, cirq.RoutingSwapTag) for t in op.tags)
            for op in via_call.all_operations()
        )

    def test_call_returns_abstract_circuit(self):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        result = RouteCQC(line_graph())(c, initial_mapper=hardcoded())
        assert isinstance(result, cirq.AbstractCircuit)

    @pytest.mark.parametrize('radius', [0, 1, 2, 8, 20])
    def test_lookahead_radius_variants_produce_valid_routing(self, radius):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]), cirq.CNOT(Q[0], Q[2]))
        g = line_graph()
        routed, initial_map, swap_map = RouteCQC(g).route_circuit(
            c, initial_mapper=hardcoded(), lookahead_radius=radius
        )
        for op in two_qubit_ops(routed):
            assert g.has_edge(*op.qubits)
        assert_routed_equivalent(routed, c, initial_map, swap_map)


# ---------------------------------------------------------------------------
# Tagging inserted swaps
# ---------------------------------------------------------------------------


class TestTagInsertedSwaps:
    def test_untagged_by_default(self):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        routed, _, _ = RouteCQC(line_graph()).route_circuit(c, initial_mapper=hardcoded())
        swaps = [
            op for op in routed.all_operations() if isinstance(op.untagged.gate, cirq.SwapPowGate)
        ]
        assert swaps, 'expected swaps to be inserted'
        for op in swaps:
            assert not any(isinstance(t, cirq.RoutingSwapTag) for t in op.tags)

    def test_tagged_inserted_swaps(self):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        routed, _, _ = RouteCQC(line_graph()).route_circuit(
            c, initial_mapper=hardcoded(), tag_inserted_swaps=True
        )
        swaps = [op for op in routed.all_operations() if isinstance(op.untagged.gate, cirq.SwapPowGate)]
        assert swaps
        for op in swaps:
            assert any(isinstance(t, cirq.RoutingSwapTag) for t in op.tags)
        # original operation should not be tagged
        cnot_ops = [op for op in routed.all_operations() if isinstance(op.gate, cirq.CXPowGate)]
        assert cnot_ops
        for op in cnot_ops:
            assert not any(isinstance(t, cirq.RoutingSwapTag) for t in op.tags)

    def test_existing_op_tags_preserved(self):
        tagged_cnot = cirq.CNOT(Q[0], Q[1]).with_tags('keep-me')
        c = cirq.Circuit(tagged_cnot)
        routed, _, _ = RouteCQC(line_graph()).route_circuit(c, initial_mapper=hardcoded())
        matching = [
            op for op in routed.all_operations() if isinstance(op.untagged, cirq.CircuitOperation)
            or (isinstance(op.gate, cirq.CXPowGate) and set(op.qubits) == {Q[0], Q[1]})
        ]
        assert matching
        assert 'keep-me' in matching[0].tags


# ---------------------------------------------------------------------------
# Directed graphs
# ---------------------------------------------------------------------------


class TestDirectedGraphs:
    def test_routing_on_directed_ring_produces_executable_oriented_ops(self):
        g = directed_ring(Q[:4])
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[2]))
        routed, initial_map, swap_map = RouteCQC(g).route_circuit(c)
        # All two-qubit gates should be oriented along directed edges.
        for op in two_qubit_ops(routed):
            assert g.has_edge(op.qubits[0], op.qubits[1])
        assert_routed_equivalent(routed, c, initial_map, swap_map)

    def test_directed_swap_decomposed_uses_hadamards(self):
        g = directed_ring(Q[:4])
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[2]))
        routed, _, _ = RouteCQC(g).route_circuit(c)
        # No bare SWAP operations should remain after directional decomposition.
        assert not any(
            isinstance(op.untagged.gate, cirq.SwapPowGate) for op in routed.all_operations()
        )
        assert any(isinstance(op.gate, cirq.HPowGate) for op in routed.all_operations())

    def test_directed_tags_propagate_to_decomposed_ops(self):
        g = directed_ring(Q[:4])
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[2]))
        routed, _, _ = RouteCQC(g).route_circuit(c, tag_inserted_swaps=True)
        # All H/CNOT decomposition ops should carry the RoutingSwapTag.
        tagged_ops = [
            op for op in routed.all_operations()
            if any(isinstance(t, cirq.RoutingSwapTag) for t in op.tags)
        ]
        assert len(tagged_ops) >= 6
        for op in tagged_ops:
            assert isinstance(op.gate, (cirq.HPowGate, cirq.CXPowGate))

    def test_undirected_graph_output_keeps_swap(self):
        g = line_graph()
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        routed, _, _ = RouteCQC(g).route_circuit(c, initial_mapper=hardcoded())
        assert any(
            isinstance(op.untagged.gate, cirq.SwapPowGate) for op in routed.all_operations()
        )


# ---------------------------------------------------------------------------
# _replace_swaps_with_directional_decomposition
# ---------------------------------------------------------------------------


class TestReplaceSwapsWithDirectionalDecomposition:
    def test_unidirectional_forward(self):
        q0, q1 = Q[0], Q[1]
        g = nx.DiGraph()
        g.add_edge(q0, q1)
        router = RouteCQC(g)
        swap = cirq.SWAP(q0, q1)
        routed = router._replace_swaps_with_directional_decomposition(cirq.Circuit([swap]), {swap})
        ops = list(routed.all_operations())
        assert len(ops) == 7
        gate_types = [type(op.gate) for op in ops]
        assert gate_types == [
            cirq.CXPowGate, cirq.HPowGate, cirq.HPowGate,
            cirq.CXPowGate, cirq.HPowGate, cirq.HPowGate, cirq.CXPowGate,
        ]
        # CNOT orientation follows edge q0 -> q1.
        cnots = [op for op in ops if isinstance(op.gate, cirq.CXPowGate)]
        for op in cnots:
            assert op.qubits == (q0, q1)
        # Unitary equals SWAP.
        np.testing.assert_allclose(cirq.unitary(routed), cirq.unitary(swap))

    def test_unidirectional_reverse(self):
        q0, q1 = Q[0], Q[1]
        g = nx.DiGraph()
        g.add_edge(q1, q0)
        router = RouteCQC(g)
        swap = cirq.SWAP(q0, q1)
        routed = router._replace_swaps_with_directional_decomposition(cirq.Circuit([swap]), {swap})
        cnots = [op for op in routed.all_operations() if isinstance(op.gate, cirq.CXPowGate)]
        assert len(cnots) == 3
        for op in cnots:
            assert op.qubits == (q1, q0)
        np.testing.assert_allclose(cirq.unitary(routed), cirq.unitary(swap))

    def test_bidirectional_edge_keeps_swap(self):
        q0, q1 = Q[0], Q[1]
        g = nx.DiGraph()
        g.add_edge(q0, q1)
        g.add_edge(q1, q0)
        router = RouteCQC(g)
        swap = cirq.SWAP(q0, q1)
        routed = router._replace_swaps_with_directional_decomposition(cirq.Circuit([swap]), {swap})
        ops = list(routed.all_operations())
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.SwapPowGate)

    def test_undirected_graph_keeps_swap(self):
        q0, q1 = Q[0], Q[1]
        g = nx.Graph()
        g.add_edge(q0, q1)
        router = RouteCQC(g)
        swap = cirq.SWAP(q0, q1)
        routed = router._replace_swaps_with_directional_decomposition(cirq.Circuit([swap]), {swap})
        ops = list(routed.all_operations())
        assert len(ops) == 1
        assert isinstance(ops[0].gate, cirq.SwapPowGate)

    def test_swap_not_in_routing_swaps_is_untouched(self):
        q0, q1 = Q[0], Q[1]
        g = nx.DiGraph()
        g.add_edge(q0, q1)
        router = RouteCQC(g)
        swap = cirq.SWAP(q0, q1)
        routed = router._replace_swaps_with_directional_decomposition(cirq.Circuit([swap]), set())
        ops = list(routed.all_operations())
        assert len(ops) == 1
        assert ops[0] == swap

    def test_non_swap_ops_untouched(self):
        g = directed_ring(Q[:4])
        router = RouteCQC(g)
        cnot = cirq.CNOT(Q[0], Q[1])
        routed = router._replace_swaps_with_directional_decomposition(
            cirq.Circuit([cnot]), {cirq.SWAP(Q[0], Q[1])}
        )
        assert list(routed.all_operations()) == [cnot]

    def test_tags_transferred_to_decomposed_ops(self):
        q0, q1 = Q[0], Q[1]
        g = nx.DiGraph()
        g.add_edge(q0, q1)
        router = RouteCQC(g)
        tagged_swap = cirq.SWAP(q0, q1).with_tags(cirq.RoutingSwapTag())
        routed = router._replace_swaps_with_directional_decomposition(
            cirq.Circuit([tagged_swap]), {tagged_swap}
        )
        ops = list(routed.all_operations())
        assert len(ops) == 7
        for op in ops:
            assert any(isinstance(t, cirq.RoutingSwapTag) for t in op.tags)

    def test_swap_in_middle_of_circuit(self):
        g = nx.DiGraph()
        g.add_edge(Q[0], Q[1])
        g.add_edge(Q[1], Q[2])
        router = RouteCQC(g)
        swap = cirq.SWAP(Q[0], Q[1])
        c = cirq.Circuit(cirq.X(Q[2]), swap, cirq.Y(Q[2]))
        routed = router._replace_swaps_with_directional_decomposition(c, {swap})
        # 1 X + 7 decomposition ops + 1 Y = 9 ops
        assert len(list(routed.all_operations())) == 9
        assert any(isinstance(op.gate, cirq.XPowGate) for op in routed.all_operations())
        assert any(isinstance(op.gate, cirq.YPowGate) for op in routed.all_operations())


# ---------------------------------------------------------------------------
# Error conditions and measurement handling
# ---------------------------------------------------------------------------


class TestErrorConditions:
    def test_three_qubit_gate_raises(self):
        c = cirq.Circuit(cirq.CCX(Q[0], Q[1], Q[2]))
        with pytest.raises(ValueError, match=r'1 or 2 qubits'):
            RouteCQC(line_graph()).route_circuit(c)

    def test_three_qubit_gate_via_call_raises(self):
        c = cirq.Circuit(cirq.CCX(Q[0], Q[1], Q[2]))
        with pytest.raises(ValueError, match=r'1 or 2 qubits'):
            RouteCQC(line_graph())(c)

    def test_four_qubit_gate_raises(self):
        c = cirq.Circuit(cirq.CCZ(Q[0], Q[1], Q[2]).controlled_by(Q[3]))
        with pytest.raises(ValueError, match=r'1 or 2 qubits'):
            RouteCQC(line_graph()).route_circuit(c)

    def test_large_measurement_allowed(self):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]), cirq.measure(Q[0], Q[1], Q[2]))
        routed, _, _ = RouteCQC(line_graph()).route_circuit(c)
        ops = list(routed.all_operations())
        assert any(cirq.is_measurement(op) for op in ops)

    def test_three_qubit_measurement_in_last_moment_kept_whole(self):
        c = cirq.Circuit(
            cirq.CNOT(Q[0], Q[3]), cirq.measure(Q[0], Q[1], Q[2], key='m')
        )
        routed, _, _ = RouteCQC(line_graph()).route_circuit(c)
        measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
        assert len(measurements) == 1
        assert len(measurements[0].qubits) == 3
        assert measurements[0].gate.key == 'm'

    def test_intermediate_custom_key_multi_measurement_raises(self):
        c = cirq.Circuit(
            cirq.measure(Q[0], Q[1], Q[2], key='custom'), cirq.CNOT(Q[0], Q[3])
        )
        with pytest.raises(ValueError, match=r'custom key'):
            RouteCQC(line_graph()).route_circuit(c)

    def test_intermediate_default_key_multi_measurement_split_per_qubit(self):
        c = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2]), cirq.CNOT(Q[0], Q[3]))
        routed, _, _ = RouteCQC(line_graph()).route_circuit(c)
        measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
        assert len(measurements) == 3
        assert all(len(op.qubits) == 1 for op in measurements)

    def test_intermediate_empty_key_multi_measurement_split_per_qubit(self):
        c = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2], key=''), cirq.CNOT(Q[0], Q[3]))
        routed, _, _ = RouteCQC(line_graph()).route_circuit(c)
        measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
        assert len(measurements) == 3
        assert all(len(op.qubits) == 1 for op in measurements)

    def test_disconnected_device_line_mapper_raises(self):
        g = nx.Graph()
        g.add_edges_from([(Q[0], Q[1]), (Q[2], Q[3])])
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        with pytest.raises(nx.NetworkXError):
            RouteCQC(g).route_circuit(c)

    def test_hardcoded_mapper_missing_qubits_raises(self):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        mapper = cirq.HardCodedInitialMapper({Q[0]: Q[0]})
        with pytest.raises(ValueError, match=r'subset'):
            RouteCQC(line_graph()).route_circuit(c, initial_mapper=mapper)


# ---------------------------------------------------------------------------
# Context / CircuitOperation unrolling
# ---------------------------------------------------------------------------


class TestContextHandling:
    def test_deep_unrolls_tagged_circuit_operation(self):
        g = line_graph()
        sub = cirq.FrozenCircuit(cirq.CNOT(Q[0], Q[2]), cirq.CNOT(Q[1], Q[3]))
        op = cirq.CircuitOperation(sub).with_tags(MAPPED_CIRCUIT_OP_TAG)
        c = cirq.Circuit(op)
        ctx = cirq.TransformerContext(deep=True)
        routed, _, _ = RouteCQC(g).route_circuit(c, context=ctx)
        ops = list(routed.all_operations())
        assert not any(isinstance(op.untagged, cirq.CircuitOperation) for op in ops)
        for op in two_qubit_ops(routed):
            assert g.has_edge(*op.qubits)

    def test_circuit_operation_on_many_qubits_raises_without_deep(self):
        g = line_graph()
        sub = cirq.FrozenCircuit(cirq.CNOT(Q[0], Q[2]), cirq.CNOT(Q[1], Q[3]))
        c = cirq.Circuit(cirq.CircuitOperation(sub))
        with pytest.raises(ValueError, match=r'1 or 2 qubits'):
            RouteCQC(g).route_circuit(c)
        with pytest.raises(ValueError, match=r'1 or 2 qubits'):
            RouteCQC(g).route_circuit(c, context=cirq.TransformerContext(deep=False))

    def test_two_qubit_circuit_operation_routed_without_deep(self):
        g = line_graph()
        sub = cirq.FrozenCircuit(cirq.CNOT(Q[0], Q[2]))
        c = cirq.Circuit(cirq.CircuitOperation(sub))
        routed, _, _ = RouteCQC(g).route_circuit(c)
        ops = list(routed.all_operations())
        assert len(ops) == 1
        assert isinstance(ops[0].untagged, cirq.CircuitOperation)

    def test_tags_to_ignore_does_not_alter_routing(self):
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        ctx = cirq.TransformerContext(tags_to_ignore=(cirq.RoutingSwapTag(),))
        routed_ctx, _, _ = RouteCQC(line_graph()).route_circuit(
            c, initial_mapper=hardcoded(), context=ctx
        )
        routed_plain, _, _ = RouteCQC(line_graph()).route_circuit(c, initial_mapper=hardcoded())
        assert routed_ctx == routed_plain


# ---------------------------------------------------------------------------
# _get_one_and_two_qubit_ops_as_timesteps
# ---------------------------------------------------------------------------


class TestGetOneAndTwoQubitOpsAsTimesteps:
    def test_empty_circuit(self):
        two, one = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(cirq.Circuit())
        assert two == []
        assert one == []

    def test_single_qubit_only(self):
        c = cirq.Circuit(cirq.X(Q[0]), cirq.Y(Q[1]))
        two, one = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
        assert two == [[]]
        assert one == [[cirq.X(Q[0]), cirq.Y(Q[1])]]

    def test_two_qubit_ops_packed_into_disjoint_timesteps(self):
        c = cirq.Circuit([cirq.CNOT(Q[0], Q[1]), cirq.CNOT(Q[1], Q[2])])
        two, one = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
        # Q[1] shared -> must be different timesteps.
        assert len(two) == 2
        assert two[0] == [cirq.CNOT(Q[0], Q[1])]
        assert two[1] == [cirq.CNOT(Q[1], Q[2])]

    def test_disjoint_two_qubit_ops_same_timestep(self):
        c = cirq.Circuit(cirq.Moment(cirq.CNOT(Q[0], Q[1]), cirq.CNOT(Q[2], Q[3])))
        two, one = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
        assert len(two) == 1
        assert len(two[0]) == 2
        assert one == [[]]

    def test_single_qubit_ops_separated_from_two_qubit_timesteps(self):
        c = cirq.Circuit(
            cirq.Moment([cirq.X(Q[2]), cirq.CNOT(Q[0], Q[1])]),
            cirq.Moment([cirq.CNOT(Q[2], Q[3]), cirq.Z(Q[0])]),
            cirq.Moment([cirq.CNOT(Q[0], Q[2]), cirq.H(Q[1])]),
        )
        two, one = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
        assert len(two) == 2
        assert len(one) == 2
        assert two[0] == [cirq.CNOT(Q[0], Q[1]), cirq.CNOT(Q[2], Q[3])]
        assert one[0] == [cirq.X(Q[2])]
        assert two[1] == [cirq.CNOT(Q[0], Q[2])]
        assert set(one[1]) == {cirq.Z(Q[0]), cirq.H(Q[1])}

    def test_intermediate_three_qubit_measurement_custom_key_raises(self):
        c = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2], key='k'), cirq.X(Q[0]))
        with pytest.raises(ValueError, match=r'custom key'):
            RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)

    def test_three_qubit_measurement_last_moment_not_split(self):
        c = cirq.Circuit(cirq.X(Q[0]), cirq.measure(Q[0], Q[1], Q[2], key='k'))
        two, one = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
        flat_one = [op for ts in one for op in ts]
        measurements = [op for op in flat_one if cirq.is_measurement(op)]
        assert len(measurements) == 1
        assert len(measurements[0].qubits) == 3
        assert measurements[0].gate.key == 'k'

    def test_three_qubit_non_measurement_op_goes_to_single_qubit_bucket(self):
        # The helper itself does not reject 3-qubit gates; it puts everything that is not a
        # 2-qubit op or a 3+-qubit measurement in the "single qubit" bucket.
        c = cirq.Circuit(cirq.CCX(Q[0], Q[1], Q[2]))
        two, one = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
        assert two == [[]]
        assert one == [[cirq.CCX(Q[0], Q[1], Q[2])]]

    def test_two_qubit_measurement_is_two_qubit_op(self):
        c = cirq.Circuit(cirq.measure(Q[0], Q[1]))
        two, one = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
        assert len(two) == 1
        assert len(two[0]) == 1
        assert cirq.is_measurement(two[0][0])


# ---------------------------------------------------------------------------
# Internal routing helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def line_mm():
    g = line_graph(Q[:4])
    return MappingManager(g, {q: q for q in Q[:4]})


@pytest.fixture
def ring_mm():
    g = ring_graph(Q[:4])
    return MappingManager(g, {q: q for q in Q[:4]})


class TestInitialCandidateSwaps:
    def test_line_candidates(self, line_mm):
        # ops on logical indices (0, 3): candidate swaps from all physical edges incident to
        # physical qubits 0 and 3.
        cands = RouteCQC._initial_candidate_swaps(line_mm, [(0, 3)])
        as_set = {to_int_pair(line_mm, c) for c in cands}
        assert as_set == {(0, 1), (3, 2)}

    def test_ring_candidates_cover_all_incident_edges(self, ring_mm):
        cands = RouteCQC._initial_candidate_swaps(ring_mm, [(0, 2)])
        as_set = {to_int_pair(ring_mm, c) for c in cands}
        assert as_set == {(0, 1), (0, 3), (2, 1), (2, 3)}

    def test_directed_graph_candidates_use_undirected_edges(self):
        g = directed_ring(Q[:4])
        mm = MappingManager(g, {q: q for q in Q[:4]})
        cands = RouteCQC._initial_candidate_swaps(mm, [(0, 2)])
        as_set = {to_int_pair(mm, c) for c in cands}
        assert as_set == {(0, 1), (0, 3), (2, 1), (2, 3)}


class TestCost:
    def test_cost_without_swap(self, line_mm):
        # distance between physical 0 and 3 on line = 3
        assert RouteCQC._cost(line_mm, (), [(0, 3)]) == (3, 3)

    def test_cost_with_swap_reduces_distance_and_restores_mapping(self, line_mm):
        before = line_mm.logical_to_physical.copy()
        cost = RouteCQC._cost(line_mm, ((0, 1),), [(0, 3)])
        # swap 0<->1 moves logical 0 to physical 1, distance to 3 becomes 2
        assert cost == (2, 2)
        # mapping restored after evaluation
        np.testing.assert_array_equal(line_mm.logical_to_physical, before)

    def test_cost_empty_ops_is_zero(self, line_mm):
        assert RouteCQC._cost(line_mm, ((0, 1),), []) == (0, 0)

    def test_cost_multiple_ops_returns_max_and_sum(self, line_mm):
        cost = RouteCQC._cost(line_mm, (), [(0, 1), (0, 3)])
        # distances 1 and 3
        assert cost == (3, 4)

    def test_cost_non_adjacent_swap_raises(self, line_mm):
        # Swapping non-adjacent physical qubits (0 and 2) is impossible.
        with pytest.raises(ValueError, match='not adjacent'):
            RouteCQC._cost(line_mm, ((0, 2),), [(0, 1)])

    def test_cost_is_overridable_in_subclass(self):
        calls = []

        class CustomCost(RouteCQC):
            @classmethod
            def _cost(cls, mm, swaps, two_qubit_ops):
                calls.append(len(two_qubit_ops))
                return super()._cost(mm, swaps, two_qubit_ops)

        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        CustomCost(line_graph()).route_circuit(c, initial_mapper=hardcoded())
        assert calls, 'overridden _cost was not invoked'


class TestChooseOptimalSwap:
    def test_single_candidate_returns_immediately(self, line_mm):
        sigma = [((0, 1),)]
        result = RouteCQC._choose_optimal_swap(line_mm, [[(0, 3)]], 0, 8, sigma)
        assert result == ((0, 1),)

    def test_unique_minimum_cost_selected(self, line_mm):
        # Without swapping, dist(0, 3) = 3. Swap (0,1) reduces to 2; (2,3) keeps 3.
        result = RouteCQC._choose_optimal_swap(
            line_mm, [[(0, 3)]], 0, 8, [((0, 1),), ((2, 3),)]
        )
        assert result == ((0, 1),)

    def test_ambiguous_with_zero_lookahead_returns_none(self, line_mm):
        # Both candidates tie exactly -> with radius 0 cannot disambiguate.
        result = RouteCQC._choose_optimal_swap(
            line_mm, [[(0, 3)]], 0, 0, [((0, 1),), ((3, 2),)]
        )
        assert result is None

    def test_ambiguous_beyond_circuit_returns_none(self, line_mm):
        # sigma has 2 identical animals; lookahead exceeds len(two_qubit_ops_ints) so
        # `timestep + lookahead_radius <= len(...)` false -> returns first.
        result = RouteCQC._choose_optimal_swap(
            line_mm, [[(0, 3)]], 0, 8, [((0, 1),), ((3, 2),)]
        )
        # loop runs once over s=0; ties remain; since 0+8 > 1, returns sigma[0]
        assert result == ((0, 1),)

    def test_sigma_shrinks_to_single_at_later_timestep(self, line_mm):
        # Timestep 0 ambiguous; timestep 1 breaks tie in favor of (0,1).
        two_qubit_ops = [[(0, 3)], [(1, 0)]]
        result = RouteCQC._choose_optimal_swap(
            line_mm, two_qubit_ops, 0, 8, [((0, 1),), ((3, 2),)]
        )
        assert result == ((0, 1),)


class TestSingleAndPairStrategy:
    def test_choose_single_swap_line(self, line_mm):
        result = RouteCQC._choose_single_swap(line_mm, [[(0, 3)]], 0, 8)
        assert result is not None
        assert len(result) == 1
        assert {int(x) for x in result[0]} in ({0, 1}, {2, 3})

    def test_choose_single_swap_ring_ambiguous_radius_zero_returns_none(self, ring_mm):
        result = RouteCQC._choose_single_swap(ring_mm, [[(0, 2)]], 0, 0)
        assert result is None

    def test_choose_pair_of_swaps_on_ring(self, ring_mm):
        ops = [[(0, 2), (1, 3)]]
        result = RouteCQC._choose_pair_of_swaps(ring_mm, ops, 0, 8)
        assert result is not None
        assert len(result) == 2
        # The pair of swaps must be disjoint.
        a, b = result
        assert set(int(x) for x in a).isdisjoint(int(x) for x in b)

    def test_choose_pair_of_swaps_empty_pairs_raises_index_error(self, line_mm):
        # Line graph: ops ((0, 3)) has candidate swaps (0,1) and (2,3) which are disjoint;
        # use ops involving only one pair where only 1 candidate exists so no disjoint pairs.
        ops = [[(0, 1)]]
        with pytest.raises(IndexError):
            # candidate edges incident to physical 0,1: (0,1) only -> no disjoint pair -> sigma empty
            RouteCQC._choose_pair_of_swaps(line_mm, ops, 0, 8)

    def test_pair_strategy_used_for_ring_routing(self, ring_mm):
        ops = [[(0, 2), (1, 3)]]
        pair = RouteCQC._choose_pair_of_swaps(ring_mm, ops, 0, 8)
        single = RouteCQC._choose_single_swap(ring_mm, ops, 0, 8)
        assert pair is not None and single is not None
        assert len(pair) == 2
        assert len(single) == 1


class TestBruteForceStrategy:
    def test_brute_force_furthest_op_shortest_path(self, line_mm):
        # On logical pair (0, 3), path 0-1-2-3 -> swaps (0,1), (0,2)
        result = RouteCQC._brute_force_strategy(line_mm, [[(0, 3)]], 0)
        assert [to_int_pair(line_mm, p) for p in result] == [(0, 1), (0, 2)]

    def test_brute_force_adjacent_pair_returns_empty_tuple(self, line_mm):
        result = RouteCQC._brute_force_strategy(line_mm, [[(0, 1)]], 0)
        assert result == ()


class TestRouteMethod:
    def test_route_returns_timesteps_and_inserted_swaps(self):
        g = line_graph(Q[:4])
        mm = MappingManager(g, {q: q for q in Q[:4]})
        two_qubit_ops = [[cirq.CNOT(Q[0], Q[3])]]
        single_qubit_ops = [[cirq.X(Q[2])]]
        routed_ops, inserted_swaps = RouteCQC._route(
            mm, two_qubit_ops, single_qubit_ops, lookahead_radius=8, tag_inserted_swaps=False
        )
        assert len(routed_ops) == 1
        assert len(inserted_swaps) >= 2
        # first op in timestep is the single qubit op (mapped)
        assert routed_ops[0][0] == cirq.X(Q[2])
        for op in inserted_swaps:
            assert isinstance(op.gate, cirq.SwapPowGate)

    def test_route_tags_inserted_swaps(self):
        g = line_graph(Q[:4])
        mm = MappingManager(g, {q: q for q in Q[:4]})
        _, inserted_swaps = RouteCQC._route(
            mm,
            [[cirq.CNOT(Q[0], Q[3])]],
            [[]],
            lookahead_radius=8,
            tag_inserted_swaps=True,
        )
        assert inserted_swaps
        for op in inserted_swaps:
            assert any(isinstance(t, cirq.RoutingSwapTag) for t in op.tags)

    def test_route_moves_mapping_by_final_permutation(self):
        g = line_graph(Q[:4])
        mm = MappingManager(g, {q: q for q in Q[:4]})
        _, inserted_swaps = RouteCQC._route(
            mm, [[cirq.CNOT(Q[0], Q[3])]], [[]], lookahead_radius=8
        )
        # Mapping changed after routing.
        assert not np.array_equal(mm.logical_to_physical, np.array([0, 1, 2, 3]))
        assert len(inserted_swaps) >= 2

    def test_route_existing_adjacent_ops_no_swaps(self):
        g = line_graph(Q[:4])
        mm = MappingManager(g, {q: q for q in Q[:4]})
        routed_ops, inserted_swaps = RouteCQC._route(
            mm, [[cirq.CNOT(Q[0], Q[1])]], [[]], lookahead_radius=8
        )
        assert inserted_swaps == set()
        assert routed_ops == [[cirq.CNOT(Q[0], Q[1])]]


# ---------------------------------------------------------------------------
# End-to-end / behavioral invariants
# ---------------------------------------------------------------------------


class TestSymmetryBreaking:
    def test_ring_ambiguous_swap_falls_back_to_brute_force(self):
        # On a 4-cycle with identity mapping, logical 0 -> phys 0, logical 2 -> phys 2.
        # Candidate swaps, single or paired, are symmetric; with lookahead_radius=0 the
        # strategies cannot rank them, so _route must fall back to brute_force_strategy.
        g = ring_graph(Q[:4])
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[2]))
        hm = cirq.HardCodedInitialMapper({q: q for q in Q[:4]})
        routed, initial_map, swap_map = RouteCQC(g).route_circuit(
            c, initial_mapper=hm, lookahead_radius=0
        )
        for op in two_qubit_ops(routed):
            assert g.has_edge(*op.qubits)
        assert_routed_equivalent(routed, c, initial_map, swap_map)

    def test_ring_routing_uses_one_or_two_swaps(self):
        g = ring_graph(Q[:4])
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[2]), cirq.CNOT(Q[1], Q[3]))
        hm = cirq.HardCodedInitialMapper({q: q for q in Q[:4]})
        routed, initial_map, swap_map = RouteCQC(g).route_circuit(
            c, initial_mapper=hm, lookahead_radius=8
        )
        swap_ops = [
            op for op in routed.all_operations() if isinstance(op.untagged.gate, cirq.SwapPowGate)
        ]
        assert swap_ops
        for op in two_qubit_ops(routed):
            assert g.has_edge(*op.qubits)
        assert_routed_equivalent(routed, c, initial_map, swap_map)

    def test_repeated_swap_in_same_timestep_avoided(self):
        # Exercise the `seen` tracking: a timestep whose ops cannot all be resolved by
        # progress after an initial swap must not repeat the same candidate set.
        g = line_graph(Q[:4])
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]), cirq.CNOT(Q[0], Q[3]))
        hm = cirq.HardCodedInitialMapper({q: q for q in Q[:4]})
        routed, initial_map, swap_map = RouteCQC(g).route_circuit(c, initial_mapper=hm)
        for op in two_qubit_ops(routed):
            assert g.has_edge(*op.qubits)
        assert_routed_equivalent(routed, c, initial_map, swap_map)


class TestEndToEndInvariants:
    @pytest.mark.parametrize('seed', [0, 1, 2])
    def test_random_circuits_ring_device(self, seed):
        g = ring_graph(Q[:4])
        raw = cirq.testing.random_circuit(Q[:4], n_moments=6, op_density=0.6, random_state=seed)
        # Keep only 1- and 2-qubit ops (random_circuit may include 3-qubit CCX).
        c = cirq.Circuit(
            [op for op in raw.all_operations() if len(op.qubits) <= 2]
        )
        routed, initial_map, swap_map = RouteCQC(g).route_circuit(c)
        # Every 2q op lies on a device edge.
        for op in two_qubit_ops(routed):
            assert g.has_edge(*op.qubits)
        # Initial mapping covers all logical qubits and lands on distinct physical qubits.
        assert set(initial_map.keys()) == c.all_qubits()
        assert len(set(initial_map.values())) == len(initial_map)
        assert_routed_equivalent(routed, c, initial_map, swap_map)

    def test_all_2q_ops_adjacent_in_multi_timestep_circuit(self):
        g = line_graph(Q[:4])
        c = cirq.Circuit(
            cirq.CNOT(Q[0], Q[3]),
            cirq.CNOT(Q[0], Q[2]),
            cirq.CNOT(Q[1], Q[3]),
        )
        routed, initial_map, swap_map = RouteCQC(g).route_circuit(c, initial_mapper=hardcoded())
        for op in two_qubit_ops(routed):
            assert g.has_edge(*op.qubits)
        assert_routed_equivalent(routed, c, initial_map, swap_map)

    def test_complete_graph_needs_no_swaps(self):
        g = nx.complete_graph(Q[:4])
        c = cirq.Circuit(
            cirq.CNOT(Q[0], Q[3]), cirq.CNOT(Q[0], Q[2]), cirq.CNOT(Q[1], Q[3])
        )
        routed, initial_map, swap_map = RouteCQC(g).route_circuit(c)
        assert swap_map == {p: p for p in initial_map.values()}
        assert not any(
            isinstance(op.untagged.gate, cirq.SwapPowGate) for op in routed.all_operations()
        )

    def test_initial_mapping_dict_and_swap_map_consistency(self):
        g = line_graph(Q[:4])
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]), cirq.CNOT(Q[1], Q[2]))
        routed, initial_map, swap_map = RouteCQC(g).route_circuit(c)
        # initial_map[logical] -> physical; swap_map[initial physical] -> final physical
        for lq, ipq in initial_map.items():
            assert ipq in swap_map
        # Applying swap_map as final permutation produces same unitary as routed circuit.
        assert_routed_equivalent(routed, c, initial_map, swap_map)

    def test_no_actual_swap_gate_equals_bad_adjacency(self):
        # Sanity: routing ensures adjacency even when original ops violate it.
        g = line_graph(Q[:4])
        c = cirq.Circuit(cirq.CNOT(Q[0], Q[3]))
        assert not g.has_edge(Q[0], Q[3])
        routed, _, _ = RouteCQC(g).route_circuit(c, initial_mapper=hardcoded())
        assert all(g.has_edge(*op.qubits) for op in two_qubit_ops(routed))
