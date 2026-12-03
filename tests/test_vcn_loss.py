import pytest
import torch

from vcn.loss import JAB


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [1e-9, 1e-20])
def test_jab_is_invariant_to_positive_weight_scale(dtype, scale):
    q_0 = torch.tensor([[0.0], [0.2], [0.8], [1.0]], dtype=dtype, requires_grad=True)
    q_t = torch.tensor([[0.1], [0.7], [0.6], [0.6]], dtype=dtype)
    weights = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=dtype)

    expected = JAB(q_0, q_t, weights)
    expected_grad = torch.autograd.grad(expected, q_0)[0]
    actual = JAB(q_0, q_t, weights * scale)
    actual_grad = torch.autograd.grad(actual, q_0)[0]

    torch.testing.assert_close(expected, torch.tensor(0.127, dtype=dtype))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_jab_zero_weights_have_finite_zero_loss_and_gradients(dtype):
    q_0 = torch.tensor([[0.2], [0.7]], dtype=dtype, requires_grad=True)
    q_t = torch.tensor([[0.5], [0.1]], dtype=dtype, requires_grad=True)

    loss = JAB(q_0, q_t, torch.zeros_like(q_0))
    gradients = torch.autograd.grad(loss, (q_0, q_t))

    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) == 0
