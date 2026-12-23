from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

import unittest
from src.train import fold, model, np, pd, torch

class Tests(unittest.TestCase):
    def test_phase(self):
        np.testing.assert_allclose(fold(np.array([1., 4., 6.9]),3.,1.),[0,0,-.1])
    def test_split(self):
        df = pd.read_csv(ROOT / "results/predictions.csv")
        self.assertTrue(df.kepid.is_unique)
        self.assertEqual(set(df.split),{'train','validation','test'})
    def test_checkpoint(self):
        net = model()
        net.load_state_dict(torch.load(ROOT / "models/cnn.pt",map_location='cpu',weights_only=True))
        net.eval()
        x = torch.tensor(np.arcsinh(np.load(ROOT / "data/processed/views.npy")/100),dtype=torch.float32)
        self.assertTrue(torch.isfinite(x).all())
        with torch.no_grad():
            np.testing.assert_allclose(net(x).sigmoid().numpy(),
                                       pd.read_csv(ROOT / "results/predictions.csv").cnn_score,atol=1e-5)
