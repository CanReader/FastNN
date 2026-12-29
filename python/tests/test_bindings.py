import struct

import pytest

import fastnn as fn


def on_cuda(tensor):
    try:
        return tensor.to("cuda")
    except ValueError:
        pytest.skip("no CUDA device")


def test_gelu_forward():
    act = fn.GELU()
    x = fn.Tensor([-2.0, -1.0, 0.0, 1.0, 2.0], [5])
    y = act.forward(x)
    assert y.shape() == [5]
    assert y.to_vec()[0] < y.to_vec()[4]
    assert y.to_vec()[2] == 0.0
    act.train()
    act.eval()
    act.to("cpu")


def test_leaky_relu_forward():
    act = fn.LeakyReLU(0.1)
    x = fn.Tensor([-2.0, -1.0, 0.0, 1.0, 2.0], [5])
    y = act.forward(x)
    assert y.to_vec() == pytest.approx([-0.2, -0.1, 0.0, 1.0, 2.0], abs=1e-5)
    act.train()
    act.eval()
    act.to("cpu")


def test_sigmoid_forward():
    act = fn.Sigmoid()
    x = fn.Tensor([0.0, 1.0, -1.0], [3])
    y = act.forward(x)
    assert abs(y.to_vec()[0] - 0.5) < 1e-6
    assert y.to_vec()[1] > 0.5
    assert y.to_vec()[2] < 0.5


def test_silu_forward():
    act = fn.SiLU()
    x = fn.Tensor([0.0, 1.0, -1.0], [3])
    y = act.forward(x)
    assert abs(y.to_vec()[0]) < 1e-6
    assert y.to_vec()[1] > 0.0
    assert y.to_vec()[2] < 0.0


def test_softmax_forward():
    act = fn.Softmax()
    x = fn.Tensor([1.0, 2.0, 3.0], [3])
    y = act.forward(x)
    assert abs(sum(y.to_vec()) - 1.0) < 1e-5
    assert all(v > 0 for v in y.to_vec())
    assert y.to_vec()[2] > y.to_vec()[1] > y.to_vec()[0]


def test_tanh_forward():
    act = fn.Tanh()
    x = fn.Tensor([0.0, 1.0, -1.0], [3])
    y = act.forward(x)
    assert abs(y.to_vec()[0]) < 1e-6
    assert y.to_vec()[1] > 0.0
    assert y.to_vec()[2] < 0.0


def test_conv1d_forward():
    conv = fn.Conv1d(3, 4, kernel=3, stride=1, padding=1)
    x = fn.Tensor.randn([2, 3, 10])
    y = conv.forward(x)
    assert y.shape() == [2, 4, 10]
    conv.train()
    conv.eval()
    conv.to("cpu")


def test_conv1d_causal():
    conv = fn.Conv1d.causal(3, 4, kernel=3, dilation=1)
    x = fn.Tensor.randn([2, 3, 10])
    y = conv.forward(x)
    assert y.shape() == [2, 4, 10]


def test_conv_transpose1d_forward():
    conv = fn.ConvTranspose1d(3, 4, kernel=3, stride=2, padding=1)
    x = fn.Tensor.randn([2, 3, 10])
    y = conv.forward(x)
    assert y.shape() == [2, 4, 19]


def test_conv_transpose2d_forward():
    conv = fn.ConvTranspose2d(3, 4, kernel=3, stride=2, padding=1)
    x = fn.Tensor.randn([2, 3, 8, 8])
    y = conv.forward(x)
    assert y.shape() == [2, 4, 15, 15]


def test_conv_transpose2d_output_size():
    conv = fn.ConvTranspose2d(3, 4, kernel=3, stride=2, padding=1)
    h, w = conv.output_size(8, 8)
    assert h == 15 and w == 15


def test_positional_encoding_forward():
    pe = fn.PositionalEncoding(dim=8, max_len=16)
    x = fn.Tensor.zeros([2, 5, 8])
    y = pe.forward(x)
    assert y.shape() == [2, 5, 8]
    assert any(v != 0.0 for v in y.to_vec())


def test_multihead_attention_forward():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    y = mha.forward(x)
    assert y.shape() == [2, 4, 8]


def test_multihead_attention_attend():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.0)
    q = fn.Tensor.randn([2, 3, 8])
    k = fn.Tensor.randn([2, 5, 8])
    v = fn.Tensor.randn([2, 5, 8])
    y = mha.attend(q, k, v, causal=False)
    assert y.shape() == [2, 3, 8]


def test_multihead_attention_attend_causal():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.0)
    q = fn.Tensor.randn([2, 3, 8])
    k = fn.Tensor.randn([2, 5, 8])
    v = fn.Tensor.randn([2, 5, 8])
    y = mha.attend(q, k, v, causal=True)
    assert y.shape() == [2, 3, 8]


def test_multihead_attention_attend_masked():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.0)
    q = fn.Tensor.randn([2, 3, 8])
    k = fn.Tensor.randn([2, 5, 8])
    v = fn.Tensor.randn([2, 5, 8])
    mask = fn.Tensor([1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0], [2, 5])
    y = mha.attend_masked(q, k, v, causal=False, key_mask=mask)
    assert y.shape() == [2, 3, 8]


def test_multihead_attention_train_eval():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.1)
    mha.train()
    mha.eval()
    mha.to("cpu")


def test_multihead_attention_parameters():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.0)
    params = mha.parameters()
    assert len(params) > 0


def test_kv_cache():
    cache = fn.KvCache()
    assert cache.len() == 0
    assert cache.is_empty()
    cache.clear()


def test_stack_cache():
    cache = fn.StackCache(3)
    assert cache.len() == 0
    assert cache.is_empty()
    cache.clear()


def test_lstm_forward():
    lstm = fn.LSTM(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    y = lstm.forward(x)
    assert y.shape() == [2, 5, 16]


def test_lstm_forward_rejects_invalid_input_shape():
    lstm = fn.LSTM(input_size=8, hidden_size=16)
    for shape in ([2, 5], [2, 5, 7], [2, 0, 8]):
        with pytest.raises(ValueError, match="LSTM expects"):
            lstm.forward(fn.Tensor.randn(shape))


def test_gru_forward_rejects_invalid_input_shape():
    gru = fn.GRU(input_size=8, hidden_size=16)
    for shape in ([2, 5], [2, 5, 7], [2, 0, 8]):
        with pytest.raises(ValueError, match="GRU expects"):
            gru.forward(fn.Tensor.randn(shape))


def test_lstm_run():
    lstm = fn.LSTM(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    h0 = fn.Tensor.zeros([2, 16])
    c0 = fn.Tensor.zeros([2, 16])
    output, h, c = lstm.run(x, h0, c0)
    assert output.shape() == [2, 5, 16]
    assert h.shape() == [2, 16]
    assert c.shape() == [2, 16]


def test_lstm_run_no_initial():
    lstm = fn.LSTM(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    output, h, c = lstm.run(x)
    assert output.shape() == [2, 5, 16]
    assert h.shape() == [2, 16]
    assert c.shape() == [2, 16]


def test_gru_forward():
    gru = fn.GRU(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    y = gru.forward(x)
    assert y.shape() == [2, 5, 16]


def test_gru_run():
    gru = fn.GRU(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    h0 = fn.Tensor.zeros([2, 16])
    output, h = gru.run(x, h0)
    assert output.shape() == [2, 5, 16]
    assert h.shape() == [2, 16]


def test_gru_run_no_initial():
    gru = fn.GRU(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    output, h = gru.run(x)
    assert output.shape() == [2, 5, 16]
    assert h.shape() == [2, 16]


def test_gru_run_rejects_invalid_input_shape():
    gru = fn.GRU(input_size=8, hidden_size=16)
    with pytest.raises(ValueError, match="GRU expects"):
        gru.run(fn.Tensor.randn([2, 5]))
    with pytest.raises(ValueError, match="GRU expects"):
        gru.run(fn.Tensor.randn([2, 5, 7]))
    with pytest.raises(ValueError, match="GRU expects"):
        gru.run(fn.Tensor.randn([2, 0, 8]))


def test_gru_run_rejects_invalid_initial_state_shape():
    gru = fn.GRU(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    with pytest.raises(ValueError, match="initial_h"):
        gru.run(x, fn.Tensor.zeros([2, 15]))
    with pytest.raises(ValueError, match="initial_h"):
        gru.run(x, fn.Tensor.zeros([1, 16]))


def test_transformer_block_encoder():
    block = fn.TransformerBlock.encoder(model_dim=8, heads=2, hidden_dim=16, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    y = block.forward(x)
    assert y.shape() == [2, 4, 8]


def test_transformer_block_causal():
    block = fn.TransformerBlock.causal(model_dim=8, heads=2, hidden_dim=16, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    y = block.forward(x)
    assert y.shape() == [2, 4, 8]


def test_transformer_block_forward_masked():
    block = fn.TransformerBlock.encoder(model_dim=8, heads=2, hidden_dim=16, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    mask = fn.Tensor([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], [2, 4])
    y = block.forward_masked(x, mask)
    assert y.shape() == [2, 4, 8]


def test_transformer_stack_encoder():
    stack = fn.TransformerStack.encoder(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    y = stack.forward(x)
    assert y.shape() == [2, 4, 8]
    assert stack.len() == 2
    assert not stack.is_empty()


def test_transformer_stack_causal():
    stack = fn.TransformerStack.causal(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    y = stack.forward(x)
    assert y.shape() == [2, 4, 8]


def test_transformer_stack_new_cache():
    stack = fn.TransformerStack.causal(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    cache = stack.new_cache()
    assert isinstance(cache, fn.StackCache)
    assert cache.len() == 0


def test_transformer_stack_forward_cached():
    stack = fn.TransformerStack.causal(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    cache = stack.new_cache()
    x = fn.Tensor.randn([2, 1, 8])
    y = stack.forward_cached(x, cache)
    assert y.shape() == [2, 1, 8]


def test_transformer_decoder_block():
    block = fn.TransformerDecoderBlock(model_dim=8, heads=2, hidden_dim=16, dropout=0.0)
    target = fn.Tensor.randn([2, 4, 8])
    memory = fn.Tensor.randn([2, 6, 8])
    y = block.decode(target, memory)
    assert y.shape() == [2, 4, 8]


def test_transformer_decoder_block_masked():
    block = fn.TransformerDecoderBlock(model_dim=8, heads=2, hidden_dim=16, dropout=0.0)
    target = fn.Tensor.randn([2, 4, 8])
    memory = fn.Tensor.randn([2, 6, 8])
    mask = fn.Tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0] * 2, [2, 6])
    y = block.decode_masked(target, memory, mask)
    assert y.shape() == [2, 4, 8]


def test_transformer_decoder():
    decoder = fn.TransformerDecoder(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    target = fn.Tensor.randn([2, 4, 8])
    memory = fn.Tensor.randn([2, 6, 8])
    y = decoder.decode(target, memory)
    assert y.shape() == [2, 4, 8]


def test_transformer_decoder_masked():
    decoder = fn.TransformerDecoder(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    target = fn.Tensor.randn([2, 4, 8])
    memory = fn.Tensor.randn([2, 6, 8])
    mask = fn.Tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0] * 2, [2, 6])
    y = decoder.decode_masked(target, memory, mask)
    assert y.shape() == [2, 4, 8]


def test_transformer_run():
    model = fn.Transformer(
        model_dim=8, heads=2, hidden_dim=16, encoder_layers=2, decoder_layers=2, dropout=0.0
    )
    source = fn.Tensor.randn([2, 4, 8])
    target = fn.Tensor.randn([2, 4, 8])
    y = model.run(source, target)
    assert y.shape() == [2, 4, 8]


def test_transformer_run_masked():
    model = fn.Transformer(
        model_dim=8, heads=2, hidden_dim=16, encoder_layers=2, decoder_layers=2, dropout=0.0
    )
    source = fn.Tensor.randn([2, 4, 8])
    target = fn.Tensor.randn([2, 4, 8])
    source_mask = fn.Tensor([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], [2, 4])
    y = model.run_masked(source, target, source_mask)
    assert y.shape() == [2, 4, 8]


def test_transformer_forward():
    model = fn.Transformer(
        model_dim=8, heads=2, hidden_dim=16, encoder_layers=2, decoder_layers=2, dropout=0.0
    )
    x = fn.Tensor.randn([2, 4, 8])
    y = model.forward(x)
    assert y.shape() == [2, 4, 8]


def test_sampler_greedy():
    sampler = fn.Sampler.greedy()
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    idx = sampler.sample(logits)
    assert idx == 1


def test_sampler_temperature():
    sampler = fn.Sampler()
    sampler.temperature(0.5)
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    idx = sampler.sample(logits)
    assert 0 <= idx < 4


def test_sampler_top_k():
    sampler = fn.Sampler()
    sampler.top_k(2)
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    idx = sampler.sample(logits)
    assert idx in (1, 3)


def test_sampler_top_p():
    sampler = fn.Sampler()
    sampler.top_p(0.5)
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    idx = sampler.sample(logits)
    assert 0 <= idx < 4


def test_sampler_repetition_penalty():
    sampler = fn.Sampler()
    sampler.repetition_penalty(2.0)
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    idx = sampler.sample_with_history(logits, [1])
    assert 0 <= idx < 4


def test_sampler_temperature_zero_is_greedy():
    sampler = fn.Sampler()
    sampler.temperature(0.0)
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    assert sampler.sample(logits) == 1


def test_beam_search_width_1_is_greedy():
    def step(ids):
        last = ids[-1]
        logits = [0.0, 0.0, 0.0]
        logits[(last + 1) % 3] = 2.0
        return logits

    beam = fn.BeamSearch(1)
    result = beam.decode([0], 3, step)
    assert result == [1, 2, 0]


def test_beam_search_width_2():
    def step(ids):
        last = ids[-1]
        logits = [0.0, 0.0, 0.0]
        logits[(last + 1) % 3] = 2.0
        logits[last] = 1.0
        return logits

    beam = fn.BeamSearch(2)
    result = beam.decode([0], 3, step)
    assert len(result) <= 3


def test_beam_search_eos_stops_early():
    def step(ids):
        return [0.0, 2.0, 0.0]

    beam = fn.BeamSearch(2)
    beam.eos(1)
    result = beam.decode([0], 5, step)
    assert result == []


def test_beam_search_length_penalty():
    def step(ids):
        return [1.0, 2.0, 0.0]

    beam = fn.BeamSearch(2)
    beam.length_penalty(1.0)
    result = beam.decode([0], 3, step)
    assert len(result) <= 3


def test_beam_search_length_penalty_rejects_non_finite_and_non_positive_values():
    for penalty in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        beam = fn.BeamSearch(2)
        with pytest.raises(ValueError, match="length_penalty must be positive"):
            beam.length_penalty(penalty)


def test_accuracy():
    preds = fn.Tensor([0.1, 0.9, 0.8, 0.2, 0.3, 0.7], [3, 2])
    targets = [1, 0, 1]
    assert fn.accuracy(preds, targets) == 1.0

    targets2 = [0, 0, 1]
    assert abs(fn.accuracy(preds, targets2) - 2 / 3) < 1e-6


def test_top_k_accuracy():
    preds = fn.Tensor([0.1, 0.9, 0.0, 0.8, 0.1, 0.1, 0.3, 0.3, 0.4], [3, 3])
    targets = [1, 0, 2]
    assert fn.top_k_accuracy(preds, targets, k=1) == 1.0
    assert fn.top_k_accuracy(preds, targets, k=2) == 1.0

    preds2 = fn.Tensor([0.9, 0.1, 0.0, 0.1, 0.9, 0.0, 0.1, 0.2, 0.7], [3, 3])
    targets2 = [1, 0, 2]
    assert fn.top_k_accuracy(preds2, targets2, k=1) == pytest.approx(1 / 3, abs=1e-5)


def test_confusion_matrix():
    cm = fn.ConfusionMatrix(3)
    assert cm.num_classes() == 3
    assert cm.total() == 0

    preds = fn.Tensor([0.1, 0.9, 0.8, 0.2], [2, 2])
    cm.add(preds, [1, 0])
    assert cm.total() == 2
    matrix = cm.matrix()
    assert matrix == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]

    assert abs(cm.precision(0) - 1.0) < 1e-6
    assert abs(cm.recall(0) - 1.0) < 1e-6
    assert abs(cm.f1(0) - 1.0) < 1e-6
    assert cm.macro_f1() >= 0.0
    assert cm.macro_precision() >= 0.0
    assert cm.macro_recall() >= 0.0


def test_confusion_matrix_out_of_range():
    cm = fn.ConfusionMatrix(2)
    with pytest.raises(ValueError):
        cm.precision(2)
    with pytest.raises(ValueError):
        cm.recall(2)
    with pytest.raises(ValueError):
        cm.f1(2)


def test_contrastive_loss():
    a = fn.Tensor([1.0, 0.0], [1, 2])
    b = fn.Tensor([1.0, 0.0], [1, 2])
    loss = fn.contrastive(a, b, [1.0], 1.0)
    assert loss.item() >= 0.0

    a2 = fn.Tensor([1.0, 0.0], [1, 2])
    b2 = fn.Tensor([0.0, 1.0], [1, 2])
    loss2 = fn.contrastive(a2, b2, [0.0], 1.0)
    assert loss2.item() >= 0.0


def test_triplet_margin_loss():
    anchor = fn.Tensor([1.0, 0.0], [1, 2])
    positive = fn.Tensor([1.0, 0.0], [1, 2])
    negative = fn.Tensor([0.0, 1.0], [1, 2])
    loss = fn.triplet_margin(anchor, positive, negative, 1.0)
    assert loss.item() >= 0.0


def test_cosine_embedding_loss():
    a = fn.Tensor([1.0, 0.0], [1, 2])
    b = fn.Tensor([1.0, 0.0], [1, 2])
    loss = fn.cosine_embedding(a, b, [1.0], 0.0)
    assert loss.item() >= 0.0


def test_margin_ranking_loss():
    x1 = fn.Tensor([0.9], [1])
    x2 = fn.Tensor([0.1], [1])
    loss = fn.margin_ranking(x1, x2, [1.0], 0.0)
    assert loss.item() >= 0.0


def test_info_nce_loss():
    queries = fn.Tensor([1.0, 0.0, 0.0, 1.0], [2, 2])
    keys = fn.Tensor([1.0, 0.0, 0.0, 1.0], [2, 2])
    loss = fn.info_nce(queries, keys, 0.5)
    assert loss.item() >= 0.0


def test_lookahead_construction_and_lr():
    params = fn.Linear(4, 3).parameters()
    inner = fn.Adam(params, lr=0.01)
    lookahead = fn.Lookahead(inner, k=3, alpha=0.5)
    assert abs(lookahead.lr() - 0.01) < 1e-6
    lookahead.set_lr(0.02)
    assert abs(lookahead.lr() - 0.02) < 1e-6


def test_lookahead_training_step():
    fn.manual_seed(42)
    model = fn.Sequential()
    model.add(fn.Linear(4, 8))
    model.add(fn.ReLU())
    model.add(fn.Linear(8, 3))
    params = model.parameters()
    inner = fn.SGD(params, 0.1, 0.0, 0.0, 0.0, False)
    lookahead = fn.Lookahead(inner, k=2, alpha=0.5)

    x = fn.Tensor.randn([4, 4])
    targets = [0, 1, 2, 0]

    initial_weights = [p.value().to_vec() for p in params]

    for _step_idx in range(6):
        lookahead.zero_grad()
        logits = model.forward(x)
        loss = fn.cross_entropy(logits, targets)
        loss.backward()
        lookahead.step()

    final_weights = [p.value().to_vec() for p in params]
    changed = any(
        any(abs(a - b) > 1e-6 for a, b in zip(wa, wb))
        for wa, wb in zip(initial_weights, final_weights)
    )
    assert changed, "Lookahead should update weights over training steps"


def test_lookahead_invalid_k():
    params = fn.Linear(4, 3).parameters()
    inner = fn.SGD(params, 0.1, 0.0, 0.0, 0.0, False)
    with pytest.raises(ValueError):
        fn.Lookahead(inner, k=0, alpha=0.5)


def test_lookahead_invalid_alpha():
    params = fn.Linear(4, 3).parameters()
    inner = fn.SGD(params, 0.1, 0.0, 0.0, 0.0, False)
    with pytest.raises(ValueError):
        fn.Lookahead(inner, k=3, alpha=1.5)


class _ConstantSchedule:
    def __init__(self, lr):
        self.lr = lr

    def lr_at(self, step):
        return self.lr


def test_warmup_lr_at():
    inner = _ConstantSchedule(0.1)
    schedule = fn.Warmup(inner, steps=5)

    assert abs(schedule.lr_at(0) - 0.1 * 1 / 5) < 1e-6
    assert abs(schedule.lr_at(1) - 0.1 * 2 / 5) < 1e-6
    assert abs(schedule.lr_at(2) - 0.1 * 3 / 5) < 1e-6
    assert abs(schedule.lr_at(3) - 0.1 * 4 / 5) < 1e-6
    assert abs(schedule.lr_at(4) - 0.1 * 5 / 5) < 1e-6

    assert abs(schedule.lr_at(5) - 0.1) < 1e-6
    assert abs(schedule.lr_at(100) - 0.1) < 1e-6


def test_warmup_repr():
    inner = _ConstantSchedule(0.1)
    schedule = fn.Warmup(inner, steps=5)
    assert "Warmup" in repr(schedule)


def test_detect_anomaly_normal():
    def good_fn():
        return 42

    assert fn.detect_anomaly(good_fn) == 42


def test_detect_anomaly_propagates_python_error():
    def bad_fn():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        fn.detect_anomaly(bad_fn)


def test_no_grad_returns_result():
    def my_fn():
        return 42

    result = fn.no_grad(my_fn)
    assert result == 42


def _make_model():
    model = fn.Sequential()
    model.add(fn.Linear(4, 8))
    model.add(fn.ReLU())
    model.add(fn.Linear(8, 3))
    return model


def test_dropout_eval_is_identity():
    dropout = fn.Dropout(0.5)
    x = fn.Tensor([1.0, 2.0, 3.0, 4.0], [4])

    dropout.eval()
    for _ in range(5):
        assert dropout.forward(x).to_vec() == pytest.approx(x.to_vec())

    dropout.train()
    dropout.eval()
    assert dropout.forward(x).to_vec() == pytest.approx(x.to_vec())


def test_batchnorm2d_eval_uses_running_statistics():
    batchnorm = fn.BatchNorm2d(1)
    batchnorm.eval()

    first = fn.Tensor([1.0, 3.0], [2, 1, 1, 1])
    different_batch = fn.Tensor([1.0, 100.0], [2, 1, 1, 1])

    first_output = batchnorm.forward(first).to_vec()
    different_output = batchnorm.forward(different_batch).to_vec()

    # The first sample must not depend on the other samples in eval mode.
    assert first_output[0] == pytest.approx(different_output[0], abs=1e-6)


def test_embedding_rejects_invalid_ids():
    embedding = fn.Embedding(vocab=8, dim=4)

    for invalid in (-1.0, 1.5, float("nan"), float("inf"), 8.0):
        with pytest.raises(ValueError, match="embedding id"):
            embedding.forward(fn.Tensor([invalid], [1]))


def test_lstm_run_with_only_initial_h():
    lstm = fn.LSTM(input_size=3, hidden_size=4)
    x = fn.Tensor.randn([2, 3, 3])
    h0 = fn.Tensor.ones([2, 4])

    output, h, c = lstm.run(x, initial_h=h0)
    assert output.shape() == [2, 3, 4]
    assert h.shape() == [2, 4]
    assert c.shape() == [2, 4]


def test_lstm_run_with_only_initial_c():
    lstm = fn.LSTM(input_size=3, hidden_size=4)
    x = fn.Tensor.randn([2, 3, 3])
    c0 = fn.Tensor.ones([2, 4])

    output, h, c = lstm.run(x, initial_c=c0)
    assert output.shape() == [2, 3, 4]
    assert h.shape() == [2, 4]
    assert c.shape() == [2, 4]


def test_no_grad_disables_parameter_gradients():
    model = fn.Linear(3, 2)
    params = model.parameters()
    x = fn.Tensor.randn([1, 3])

    loss = fn.no_grad(lambda: model.forward(x).sum())
    loss.backward()

    assert all(param.grad() is None for param in params)


def test_detect_anomaly_catches_non_finite_gradients():
    layer = fn.Linear(1, 1)
    weight, bias = layer.parameters()
    weight.set_value(fn.Tensor([-1.0], [1, 1]))
    bias.set_value(fn.Tensor([0.0], [1]))

    def bad_backward():
        # The negative output keeps the Sqrt backward rule on the autograd graph.
        layer.forward(fn.Tensor([1.0], [1, 1])).sqrt().sum().backward()

    with pytest.raises(RuntimeError, match="anomaly"):
        fn.detect_anomaly(bad_backward)


def test_sequential_named_parameters_match_rust_paths():
    model = _make_model()
    names = [name for name, _ in model.named_parameters()]
    assert names == ["0.weight", "0.bias", "2.weight", "2.bias"]


def test_embedding_lookup_rejects_out_of_range_ids():
    embedding = fn.Embedding(vocab=4, dim=2)
    with pytest.raises(ValueError, match="embedding id"):
        embedding.lookup([0, 4])


def test_metrics_raise_value_error_for_invalid_inputs():
    predictions = fn.Tensor([0.1, 0.9, 0.8, 0.2], [2, 2])
    with pytest.raises(ValueError, match="2-D"):
        fn.accuracy(fn.Tensor([0.1, 0.9], [2]), [1, 0])
    with pytest.raises(ValueError, match="batch"):
        fn.accuracy(fn.Tensor([], [0, 2]), [])
    with pytest.raises(ValueError, match="targets"):
        fn.accuracy(predictions, [1])
    with pytest.raises(ValueError, match="outside"):
        fn.accuracy(predictions, [1, 2])
    with pytest.raises(ValueError, match="k must be"):
        fn.top_k_accuracy(predictions, [1, 0], 0)
    with pytest.raises(ValueError, match="k must be"):
        fn.top_k_accuracy(predictions, [1, 0], 3)
    with pytest.raises(ValueError, match="num_classes"):
        fn.ConfusionMatrix(0)
    matrix = fn.ConfusionMatrix(2)
    with pytest.raises(ValueError, match="predictions have"):
        matrix.add(fn.Tensor([0.1, 0.9, 0.2, 0.8, 0.1, 0.9], [2, 3]), [1, 2])
    with pytest.raises(ValueError, match="outside"):
        matrix.add(predictions, [0, 2])


def test_metric_losses_raise_value_error_for_invalid_inputs():
    a = fn.Tensor([1.0, 0.0], [1, 2])
    b = fn.Tensor([0.0, 1.0], [1, 2])
    with pytest.raises(ValueError, match="targets"):
        fn.cosine_embedding(a, b, [], 0.0)
    with pytest.raises(ValueError, match="only -1 or 1"):
        fn.cosine_embedding(a, b, [0.0], 0.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        fn.triplet_margin(a, fn.Tensor([1.0, 2.0, 3.0], [1, 3]), b, 1.0)
    with pytest.raises(ValueError, match="margin must be finite"):
        fn.triplet_margin(a, b, b, float("inf"))
    with pytest.raises(ValueError, match="scores"):
        fn.margin_ranking(a, b, [], 0.0)
    with pytest.raises(ValueError, match="only -1 or 1"):
        fn.margin_ranking(fn.Tensor([1.0], [1]), fn.Tensor([0.0], [1]), [0.0], 0.0)
    with pytest.raises(ValueError, match="only 0 or 1"):
        fn.contrastive(a, b, [-1.0], 1.0)
    with pytest.raises(ValueError, match="temperature"):
        fn.info_nce(a, b, 0.0)
    with pytest.raises(ValueError, match="temperature"):
        fn.info_nce(a, b, float("nan"))


def test_losses_raise_value_error_for_invalid_inputs():
    prediction = fn.Tensor([0.2, 0.8], [2])
    target = fn.Tensor([0.0, 1.0], [2])
    with pytest.raises(ValueError, match="delta"):
        fn.huber(prediction, target, 0.0)
    with pytest.raises(ValueError, match="delta"):
        fn.huber(prediction, target, float("nan"))
    with pytest.raises(ValueError, match="2-D"):
        fn.nll(prediction, [0, 1])
    with pytest.raises(ValueError, match="targets"):
        fn.nll(fn.Tensor([0.1, 0.9, 0.8, 0.2], [2, 2]), [0])
    with pytest.raises(ValueError, match="outside"):
        fn.nll(fn.Tensor([0.1, 0.9, 0.8, 0.2], [2, 2]), [0, 2])
    with pytest.raises(ValueError, match="gamma"):
        fn.focal_bce_with_logits(prediction, target, -1.0, 0.25)
    with pytest.raises(ValueError, match="alpha"):
        fn.focal_bce_with_logits(prediction, target, 2.0, 1.5)


def test_tensor_shape_ops_reject_invalid_ranges():
    matrix = fn.Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    with pytest.raises(ValueError, match="expected 1"):
        matrix.squeeze(0)
    with pytest.raises(ValueError, match="exceeds axis"):
        matrix.narrow(0, 1, 2)
    with pytest.raises(ValueError, match="overflows"):
        matrix.narrow(0, 1, 2 ** (8 * struct.calcsize("P")) - 1)


def test_tensor_cat_and_stack_validate_shapes_and_axes():
    a = fn.Tensor([1.0, 2.0], [1, 2])
    b = fn.Tensor([3.0, 4.0], [1, 2])
    assert fn.Tensor.cat([a, b], 0).shape() == [2, 2]
    assert fn.Tensor.stack([a, b], 0).shape() == [2, 1, 2]
    with pytest.raises(ValueError, match="axis"):
        fn.Tensor.cat([a, b], 2)
    with pytest.raises(ValueError, match="axis"):
        fn.Tensor.stack([a, b], 4)
    with pytest.raises(ValueError, match="incompatible shape"):
        fn.Tensor.cat([a, fn.Tensor([1.0, 2.0, 3.0], [1, 3])], 0)
    with pytest.raises(ValueError, match="expected"):
        fn.Tensor.stack([a, fn.Tensor([1.0, 2.0, 3.0], [1, 3])], 0)


def test_lstm_rejects_invalid_initial_state_shapes():
    lstm = fn.LSTM(input_size=3, hidden_size=4)
    x = fn.Tensor.randn([2, 3, 3])
    with pytest.raises(ValueError, match="initial_h must have shape"):
        lstm.run(x, initial_h=fn.Tensor.zeros([2, 3]))
    with pytest.raises(ValueError, match="initial_c must have shape"):
        lstm.run(x, initial_c=fn.Tensor.zeros([1, 4]))


def test_load_legacy_numeric_checkpoint(tmp_path):
    path = tmp_path / "legacy.fdl"

    fn.manual_seed(123)
    source = _make_model()
    source_params = source.parameters()

    # Recreate the original version-1 .fdl layout with numeric parameter keys.
    with path.open("wb") as checkpoint:
        checkpoint.write(struct.pack("<III", 0x46444C00, 1, len(source_params)))
        for index, param in enumerate(source_params):
            name = str(index).encode("utf-8")
            values = param.value().to_vec()
            shape = param.value().shape()
            checkpoint.write(struct.pack("<I", len(name)))
            checkpoint.write(name)
            checkpoint.write(struct.pack("<I", len(shape)))
            checkpoint.write(struct.pack(f"<{len(shape)}I", *shape))
            checkpoint.write(struct.pack(f"<{len(values)}f", *values))

    fn.manual_seed(456)
    restored = _make_model()
    fn.load(restored, str(path))

    for expected, actual in zip(source_params, restored.parameters()):
        assert actual.value().to_vec() == pytest.approx(expected.value().to_vec())
