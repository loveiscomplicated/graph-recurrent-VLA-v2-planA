import numpy as np
import pytest
import torch

from src.envs.panda_actions import bound_action
from src.models.graph.encoder import PackedGraphs
from src.perception.geometry import GeometryConfig, GraphBuilder
from src.policies.graph_recurrent import GraphRecurrentPolicy, ModelConfig
from src.training.losses import behavior_cloning_loss

from test_geometry import frame


def graph_sequence():
    builder = GraphBuilder(GeometryConfig(max_nodes=9, voxel_size_m=0.001))
    return [
        builder(frame(np.full((4, 4), 0.2, np.float32))),
        builder(frame(np.zeros((3, 3), np.float32))),
        builder(frame(np.full((2, 3), 0.2, np.float32))),
    ]


def assert_update(module, previous):
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in module.parameters())
    assert any(not torch.equal(previous[name], value) for name, value in module.named_parameters())


def test_variable_nodes_joint_backward_and_masked_loss():
    torch.manual_seed(13)
    torch.set_num_threads(1)
    model = GraphRecurrentPolicy(ModelConfig())
    graphs = graph_sequence()
    assert [len(graph.nodes) for graph in graphs] == [9, 0, 6]
    device = torch.device("cpu")
    packed = PackedGraphs.from_graphs(graphs, device)
    latent = model.graph_encoder(packed)
    assert latent.shape == (3, 256)
    assert torch.isfinite(latent).all()
    assert (latent[1] == 0).all()
    empty = model.graph_encoder(PackedGraphs.from_graphs([graphs[1]], device))
    assert (empty == 0).all()

    for index, graph in enumerate(graphs):
        individual = model.graph_encoder(PackedGraphs.from_graphs([graph], device))
        torch.testing.assert_close(latent[index], individual[0], atol=1e-5, rtol=1e-5)

    model_parts = (model.graph_encoder, model.controller)
    initial = [{name: param.detach().clone() for name, param in part.named_parameters()} for part in model_parts]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    prediction, _ = model(packed, torch.randn(2, 2, 25), torch.arange(3))
    assert prediction.shape == (2, 2, 7)
    target = torch.randn_like(prediction)
    target[..., 6] = 1
    target[1, 1] = torch.nan
    mask = torch.tensor([[True, True], [True, False]])
    loss = behavior_cloning_loss(prediction, target, mask)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    for part, previous in zip(model_parts, initial, strict=True):
        assert_update(part, previous)


@pytest.mark.parametrize("convolution_width", [1, 4])
def test_streaming_matches_full_sequence_and_reset(convolution_width):
    torch.manual_seed(12)
    torch.set_num_threads(1)
    config = ModelConfig(graph_hidden=12, graph_layers=2, graph_readout=16, d_model=16, d_conv=convolution_width)
    model = GraphRecurrentPolicy(config).eval()
    graphs = graph_sequence()
    device = torch.device("cpu")
    robot = torch.randn(1, 3, config.robot_dim)
    with torch.no_grad():
        sequence, final = model(PackedGraphs.from_graphs(graphs, device), robot, torch.arange(3))
        outputs, state = [], None
        for index, graph in enumerate(graphs):
            single = PackedGraphs.from_graphs([graph], device)
            output, state = model(single, robot[:, index:index + 1], torch.zeros(1, dtype=torch.long), state)
            outputs.append(output)
        torch.testing.assert_close(sequence, torch.cat(outputs, dim=1), atol=2e-6, rtol=2e-6)
        for expected, actual in zip(final, state, strict=True):
            torch.testing.assert_close(expected, actual, atol=2e-6, rtol=2e-6)
        first = PackedGraphs.from_graphs([graphs[0]], device)
        restarted, _ = model(first, robot[:, :1], torch.zeros(1, dtype=torch.long), state=None)
        torch.testing.assert_close(outputs[0], restarted, atol=2e-6, rtol=2e-6)


def test_expert_rotation_saturation_preserves_direction():
    command = np.array([2.0, -2.0, 0.4, 1.4, 0.2, -0.3, -1.0], np.float32)
    bounded = bound_action(command)
    np.testing.assert_allclose(bounded[:3], [1, -1, 0.4])
    np.testing.assert_allclose(bounded[3:6], command[3:6] / np.linalg.norm(command[3:6]))
    assert bounded[6] == -1.0
