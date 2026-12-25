"""Unit tests for token fusion, mMIMO channels, memory/retrieval, JSC, RL, and metrics."""

import numpy as np
import torch

from src.config import fast_sim_config, paper_config
from src.channel.mimo import (
    MassiveMIMOChannel,
    lmmse_receive_vectors,
    rzf_precoding_vectors,
    svd_precoding_vectors,
)
from src.semantic.token_fusion import (
    TokenFusionModule,
    compute_functional_linearity,
    mlerp_merge_tokens,
    prune_tokens,
    select_transition_depth,
)
from src.semantic.memory import DistributedMemoryModule, MemoryEntry, SharedExpandingEmbedding
from src.semantic.retrieval import (
    DistillationRetrievalLoss,
    RawDotProductRetriever,
    SpeechContextRetriever,
)
from src.jsc.codecs import build_jsc_pair
from src.rl.env import SemanticDialogueEnv
from src.rl.agents import build_rl_agent
from src.utils.metrics import (
    effective_speech_duration_s,
    rouge_l_score,
    symbol_compression_ratio,
)
from src.baselines.systems import BENCHMARK_VARIANTS, make_variant_config


def test_paper_config_defaults():
    cfg = paper_config()
    assert cfg.channel.num_antennas == 64
    assert cfg.channel.num_users == 5
    assert cfg.retrieval.memory_capacity == 10
    assert cfg.retrieval.max_input_length == 4096
    assert cfg.token_fusion.num_reduce == 60
    assert cfg.token_fusion.transition_depth == 3
    assert cfg.redq.ensemble_size == 10
    assert cfg.redq.subset_size == 3


def test_prune_and_mlerp_shapes_and_norm():
    cfg = fast_sim_config().token_fusion
    x = torch.randn(2, 20, cfg.embed_dim)
    pos = torch.randn(2, 20, cfg.embed_dim)

    p_out, p_pos = prune_tokens(x, pos, num_reduce=4, window_size=6)
    assert p_out.shape == (2, 16, cfg.embed_dim)
    assert p_pos is not None and p_pos.shape == (2, 16, cfg.embed_dim)

    m_out, m_pos = mlerp_merge_tokens(x, pos, num_reduce=4)
    assert m_out.shape == (2, 16, cfg.embed_dim)
    assert m_pos is not None and m_pos.shape == (2, 16, cfg.embed_dim)

    # Verify MLERP exact dominant-norm preservation on a single group of 2 tokens
    g = torch.tensor([[[3.0, 0.0], [0.0, 4.0]]])
    merged, _ = mlerp_merge_tokens(g, None, num_reduce=1)
    assert torch.allclose(torch.linalg.norm(merged[0, 0]), torch.tensor(4.0), atol=1e-4)

    # Verify hybrid switch at depth d
    assert TokenFusionModule(1, cfg).method == "prune"
    assert TokenFusionModule(cfg.transition_depth, cfg).method == "mlerp"


def test_functional_linearity_exact_linear_is_one():
    pairs = [(torch.randn(8), torch.randn(8)) for _ in range(5)]
    fl_lin = compute_functional_linearity(lambda t: 2.0 * t + 0.5, pairs, num_interp_steps=10)
    assert abs(fl_lin - 1.0) < 1e-4
    fl_nonlin = compute_functional_linearity(lambda t: torch.sin(3.0 * t), pairs, num_interp_steps=10)
    assert fl_nonlin < 1.0
    assert select_transition_depth([0.4, 0.6, 0.72, 0.85], threshold=0.7) == 2


def test_mimo_channels_and_precoders():
    cfg = fast_sim_config().channel
    ch = MassiveMIMOChannel(cfg)
    for ctype in ("awgn", "rayleigh", "rician"):
        h_t, h_e = ch.sample_channel(num_users=5, channel_type=ctype)
        assert h_t.shape == (64, 5)
        assert h_e.shape == (64, 5)
        assert torch.is_complex(h_t)

        w_ul = lmmse_receive_vectors(h_e, user_power_w=ch.user_power_w, noise_var=ch.noise_variance())
        assert w_ul.shape == (64, 5)

        w_dl = rzf_precoding_vectors(h_e, regularization=1.0)
        assert w_dl.shape == (64, 5)
        col_norms = torch.linalg.norm(w_dl, dim=0)
        assert torch.allclose(col_norms, torch.ones(5), atol=1e-5)

        u_svd, s_svd = svd_precoding_vectors(h_e)
        assert u_svd.shape == (64, 5) and s_svd.shape == (5,)

        tx = torch.complex(torch.randn(5, 32), torch.randn(5, 32))
        rx_u, st_u = ch.transmit_uplink(tx, h_t, h_e)
        assert rx_u.shape == tx.shape and torch.isfinite(st_u.delays_ms).all()
        rx_d, st_d = ch.transmit_downlink(tx, h_t, h_e)
        assert rx_d.shape == tx.shape and torch.isfinite(st_d.delays_ms).all()


def test_distributed_memory_and_expanding_embedding():
    mem = DistributedMemoryModule(num_users=2, capacity=3)
    for t in range(5):
        mem.push(0, MemoryEntry(t, torch.tensor([t, t]), torch.tensor([t])))
    q = mem.get_queue(0)
    assert len(q) == 3
    assert [e.time_slot for e in q] == [4, 3, 2]

    emb = SharedExpandingEmbedding(initial_vocab_size=10, embed_dim=8)
    out = emb(torch.tensor([1, 5, 12, 15]))
    assert out.shape == (4, 8)
    assert emb.vocab_size == 12


def test_scr_and_kd_loss():
    cfg = fast_sim_config().retrieval
    ret = SpeechContextRetriever(vocab_size=100, cfg=cfg)
    entries = [
        MemoryEntry(t, torch.randint(0, 100, (12,)), torch.randint(0, 100, (6,)), torch.randint(0, 100, (4,)))
        for t in range(5)
    ]
    q = torch.randint(0, 100, (10,))
    res = ret.retrieve(entries, q, current_passage_len=40, max_input_length=90)
    assert res.total_length + 40 + 10 <= 90

    raw = RawDotProductRetriever(cfg).retrieve(entries, q, current_passage_len=40, max_input_length=90)
    assert raw.total_length + 40 + 10 <= 90

    kd = DistillationRetrievalLoss(0.5, 0.5)
    qs = ret.encode_sequence(torch.randint(0, 100, (4, 10)))
    cs = ret.encode_sequence(torch.randint(0, 100, (4, 10)))
    loss = kd(qs, cs, qs.detach(), cs.detach())
    assert torch.isfinite(loss) and loss.item() > 0


def test_all_jsc_codecs_roundtrip():
    cfg = fast_sim_config().jsc
    for kind in ("lstm", "gru", "tcn", "tcn_attn", "transformer", "mlp"):
        pair = build_jsc_pair(cfg, jsc_type=kind)
        x_ul = torch.randn(3, 20, cfg.ul_embed_dim)
        sym_ul = pair.ul_encoder(x_ul)
        assert torch.is_complex(sym_ul)
        rec_ul = pair.ul_decoder(sym_ul, seq_len=20)
        assert rec_ul.shape == x_ul.shape

        x_dl = torch.randn(3, 10, cfg.dl_embed_dim)
        sym_dl = pair.dl_encoder(x_dl)
        assert torch.is_complex(sym_dl)
        rec_dl = pair.dl_decoder(sym_dl, seq_len=10)
        assert rec_dl.shape == x_dl.shape

    # GRU must be strictly lighter than LSTM in both params and FLOPs
    from src.utils.metrics import count_trainable_parameters, estimate_linear_lstm_flops
    lstm_pair = build_jsc_pair(cfg, jsc_type="lstm")
    gru_pair = build_jsc_pair(cfg, jsc_type="gru")
    assert count_trainable_parameters(gru_pair.ul_encoder) < count_trainable_parameters(lstm_pair.ul_encoder)
    assert estimate_linear_lstm_flops(gru_pair.ul_encoder, seq_len=20) < estimate_linear_lstm_flops(
        lstm_pair.ul_encoder, seq_len=20
    )


def test_rl_env_and_all_agents():
    cfg = fast_sim_config()
    env = SemanticDialogueEnv(cfg)
    s = env.reset()
    assert s.shape == (env.state_dim,)
    a = np.zeros(env.action_dim, dtype=np.float32)
    ns, r, done, info = env.step(a)
    assert ns.shape == s.shape and np.isfinite(r) and not done
    assert "avg_delay_ms" in info

    dev = torch.device("cpu")
    for algo in ("redq", "sac", "td3", "ddpg"):
        agent = build_rl_agent(algo, env.state_dim, env.action_dim, cfg.redq, dev)
        for _ in range(cfg.redq.batch_size + 2):
            act = agent.select_action(s)
            ns, r, d, _ = env.step(act)
            agent.buffer.push(s, act, r, ns, d)
            s = env.reset() if d else ns
        metrics = agent.update()
        assert np.isfinite(metrics["q_loss"])


def test_metrics_and_variants():
    score = rouge_l_score("the cat sat on the mat", "the cat sat on a mat")
    assert 0.8 < score["f1"] < 1.0
    assert abs(rouge_l_score([1, 2, 3], [1, 2, 3])["f1"] - 1.0) < 1e-6
    assert symbol_compression_ratio(42_000, 941_714) > 0.95
    assert effective_speech_duration_s(4096, 50, 12, 60, 1900) > 100.0

    base = fast_sim_config()
    for name in BENCHMARK_VARIANTS:
        vc = make_variant_config(base, name)
        assert vc is not None
