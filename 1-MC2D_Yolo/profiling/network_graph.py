"""CUDA Graph probe for YOLO26n-Pose. Leave loss, AMP scaler, updates and EMA eager."""
import torch


class Prediction(torch.nn.Module):
    """Capture only the network. Feature maps supply shapes/anchor metadata in the loss."""

    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self, x):
        pred = self.net.predict(x)
        assert set(pred) == {"one2one", "one2many"}
        for branch in pred.values():
            assert set(branch) == {"boxes", "scores", "kpts", "kpts_sigma", "feats"}
            branch["feats"] = [t.detach() for t in branch["feats"]]
        return pred


class NetworkGraph:
    def __init__(self, model, image):
        self.shape = image.shape
        self.replays = 0
        assert model.training and torch.is_autocast_enabled()
        # Capture reuses the actual parameters and buffers. Undo the warm-up
        # BN updates in place so that replay starts from the same state as eager.
        buffers = [(b,b.detach().clone()) for b in model.buffers()]
        rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        with torch.amp.autocast("cuda", cache_enabled=False):
            # Pose26's normalizing-flow parameters participate only in the external loss.
            self.forward = torch.cuda.make_graphed_callables(
                Prediction(model), (image.detach().clone(),),
                num_warmup_iters=3, allow_unused_input=True,
            )
        with torch.no_grad():
            for buf, initial in buffers:
                buf.copy_(initial)
        torch.set_rng_state(rng[0])
        torch.cuda.set_rng_state(rng[1])

    def __call__(self, image):
        assert self.forward.training and image.shape == self.shape
        self.replays += 1
        return self.forward(image)
