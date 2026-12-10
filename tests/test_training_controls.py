import contextlib
import io
import unittest

import torch

from run_gr_rec_blo import _combine_tokenizer_gradients, parse_args


class GradientSurgeryTests(unittest.TestCase):
    def test_conflicting_matrix_uses_whole_tensor(self):
        grad_id = torch.tensor([[3.0, 0.0], [1.0, 0.0]])
        grad_rec = torch.tensor([[-1.0, 0.0], [2.0, 0.0]])
        gamma = 0.5

        combined = _combine_tokenizer_gradients(grad_id, grad_rec, gamma)
        projected = combined - gamma * grad_id

        torch.testing.assert_close(projected, torch.tensor([[-0.7, 0.0], [2.1, 0.0]]))
        torch.testing.assert_close(
            (projected * grad_id).sum(), torch.tensor(0.0), atol=1e-6, rtol=0.0
        )
        torch.testing.assert_close(grad_rec, torch.tensor([[-1.0, 0.0], [2.0, 0.0]]))

    def test_nonconflicting_and_zero_tokenizer_gradient(self):
        grad_rec = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        for grad_id in (grad_rec, torch.zeros_like(grad_rec)):
            with self.subTest(grad_id=grad_id):
                torch.testing.assert_close(
                    _combine_tokenizer_gradients(grad_id, grad_rec, 0.5),
                    0.5 * grad_id + grad_rec,
                )

    def test_half_precision_products_accumulate_in_float32(self):
        grad_id = torch.tensor([[1e-4, 0.0]], dtype=torch.float16)
        grad_rec = -grad_id
        torch.testing.assert_close(
            _combine_tokenizer_gradients(grad_id, grad_rec, 0.0),
            torch.zeros_like(grad_rec),
            atol=0.0,
            rtol=0.0,
        )


class GradientSurgeryCliTests(unittest.TestCase):
    def test_default_true_and_explicit_values(self):
        self.assertIs(parse_args([]).pcgrad, True)
        for value, expected in (("True", True), ("1", True), ("False", False), ("0", False)):
            with self.subTest(value=value):
                self.assertIs(parse_args(["--pcgrad", value]).pcgrad, expected)

    def test_invalid_flag_value_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            parse_args(["--pcgrad", "maybe"])
        self.assertEqual(cm.exception.code, 2)
