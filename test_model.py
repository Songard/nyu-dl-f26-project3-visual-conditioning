"""CPU checks of the actual conditioning operations, using reduced width."""
import tempfile
import unittest
from pathlib import Path

import torch

from model.flow import encode, objective, sample, score
from model.network import Generator, LowRank
from model.run import restore, save_trainable, synthetic


class TestGenerator(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3407)
        self.model = Generator()
        self.batch = synthetic()
        self.noise = torch.randn_like(self.batch["target"])

    def test_zero_initialization_and_lora(self):
        model = self.model
        x = self.noise
        with torch.no_grad():
            initial = model(x, .8, self.batch)
            self.assertTrue(torch.equal(initial, model(x, .8, self.batch, zero=True)))
            self.assertTrue(torch.equal(initial, model(x, .8, self.batch, keep="none")))
            model.add_adapters()
            self.assertTrue(torch.equal(initial, model(x, .8, self.batch)))
        self.assertEqual(sum(isinstance(m, LowRank) for m in model.modules()), 400)
        opt = model.optimizer()
        params = [id(p) for group in opt.param_groups for p in group["params"]]
        self.assertEqual(len(params), len(set(params)))
        self.assertEqual(set(params), {id(p) for p in model.parameters() if p.requires_grad})
        model.recompute = True
        objective(model, self.batch, torch.Generator().manual_seed(1)).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters() if p.requires_grad))
        self.assertGreater(model.dit.blocks[0].self_attn.q.up.weight.grad.abs().sum(), 0)
        self.assertIsNone(model.dit.blocks[0].self_attn.q.fixed.weight.grad)

    def test_pair_and_masks(self):
        # Deliberately turn on the zero projections for a test of the data paths.
        with torch.no_grad():
            for block in self.model.control.vace_blocks:
                torch.nn.init.eye_(block.after_proj.weight)
            torch.nn.init.eye_(self.model.control.vace_blocks[0].before_proj.weight)
        args = self.model, self.batch, self.noise, 2
        pred, views = sample(*args, probes=(1,))
        baseline, _ = sample(*args, zero=True)
        plain, _ = sample(*args)
        self.assertTrue(torch.equal(pred, plain))
        self.assertFalse(torch.equal(pred, baseline))
        self.assertFalse(torch.equal(views["1_first4"], views["1_last4"]))
        for v in (pred, baseline, *views.values()):
            self.assertTrue(torch.equal(v[:, :, 0], self.batch["target"][:, :, 0]))
        self.batch["target"][:, :, 1:].fill_(float("nan"))
        self.assertTrue(torch.equal(sample(*args)[0], pred))

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"trainable.pt"
            save_trainable(self.model, file)
            param = self.model.dit.blocks[0].self_attn.attn.gates
            with torch.no_grad():
                param.fill_(1.)
            restore(self.model, file)
            self.assertEqual(param.abs().sum().item(), 0.)

    def test_data_layout(self):
        def stub(x):
            return x[:, :1, ::4, ::8, ::8].expand(-1, 16, -1, -1, -1)
        lengths = dict(target=33, reference=8, history=8, render=33, render_history=8)
        rgb = {k: torch.zeros(1, n, 32, 32, 3) for k,n in lengths.items()}
        batch = encode(dict(rgb, text=self.batch["text"]), stub)
        self.assertEqual(batch["render"].shape, (1,16,12,4,4))
        self.assertEqual(batch["reference"].size(2), 8)
        self.assertEqual(batch["history"].size(2), 3)
        self.assertTrue((batch["white"] == 1).all())

    def test_scoring(self):
        pred = torch.full((33, 2, 2, 3), 25.5)
        pred[0] = 111
        pred[:, 0] = 220
        mask = torch.tensor([[False, False], [True, True]])
        psnr, _ = score(pred, torch.zeros_like(pred), mask,
                        lambda x,y: (x-y).abs().mean(dim=(1,2,3)))
        self.assertAlmostEqual(psnr, 20.)


if __name__ == "__main__":
    unittest.main()
