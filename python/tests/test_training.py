import fastnn as fn


def test_linear_forward_shape():
    lin = fn.Linear(8, 16)
    x = fn.Tensor.randn([4, 8])
    y = lin.forward(x)
    assert y.shape() == [4, 16]


def test_sequential_forward():
    model = fn.Sequential()
    model.add(fn.Linear(8, 16))
    model.add(fn.ReLU())
    model.add(fn.Linear(16, 3))
    x = fn.Tensor.randn([4, 8])
    logits = model.forward(x)
    assert logits.shape() == [4, 3]


def test_sequential_parameters():
    model = fn.Sequential()
    model.add(fn.Linear(8, 16))
    model.add(fn.ReLU())
    model.add(fn.Linear(16, 3))
    params = model.parameters()
    # 2 params per Linear (weight + bias), 2 Linear layers = 4 params
    assert len(params) == 4


def test_training_step_decreases_loss():
    fn.manual_seed(42)

    model = fn.Sequential()
    model.add(fn.Linear(4, 8))
    model.add(fn.ReLU())
    model.add(fn.Linear(8, 3))
    opt = fn.Adam(model.parameters(), lr=1e-1)

    x = fn.Tensor.randn([16, 4])
    targets = [0, 1, 2] * 5 + [0]  # 16 targets

    losses = []
    for _ in range(20):
        logits = model.forward(x)
        loss = fn.cross_entropy(logits, targets)
        losses.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Loss should decrease over training
    assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]} -> {losses[-1]}"


def test_adam_lr():
    params = fn.Linear(4, 3).parameters()
    opt = fn.Adam(params, lr=0.01)
    assert abs(opt.lr() - 0.01) < 1e-6
    opt.set_lr(0.001)
    assert abs(opt.lr() - 0.001) < 1e-6


def test_train_eval_mode():
    model = fn.Sequential()
    model.add(fn.Linear(4, 3))
    model.add(fn.ReLU())
    model.train()
    model.eval()  # should not raise


class Plain:
    """Only what `Sequential.add` asks for: `forward` and `parameters`."""

    def forward(self, x):
        return x

    def parameters(self):
        return []


class Recorder(Plain):
    def __init__(self):
        self.calls = []

    def train(self):
        self.calls.append("train")

    def eval(self):
        self.calls.append("eval")


def test_train_and_eval_skip_layers_without_them():
    recorder = Recorder()
    model = fn.Sequential()
    model.add(Plain())
    model.add(recorder)
    model.train()
    model.eval()
    assert recorder.calls == ["train", "eval"]
