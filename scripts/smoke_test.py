"""End-to-end smoke test verifying Algorithm 1 (4-step training) & Algorithm 2 (REDQ)."""

from __future__ import annotations

import json
from src.config import fast_sim_config
from src.data.dataset import SyntheticMultiTurnDialogueDataset
from src.training.trainer import FourStepTrainer
from src.utils.metrics import count_trainable_parameters


def main() -> None:
    cfg = fast_sim_config()
    cfg.semantic.epochs = 2
    cfg.jsc.epochs = 2
    cfg.training.end_to_end_epochs = 2
    cfg.redq.num_episodes = 15
    cfg.redq.prefill_steps = 40
    cfg.redq.utd_ratio = 2

    train_ds = SyntheticMultiTurnDialogueDataset(cfg, num_rounds=3, seed=42)
    eval_ds = SyntheticMultiTurnDialogueDataset(cfg, num_rounds=2, seed=99)

    trainer = FourStepTrainer(cfg)
    fl_scores, depth = trainer.system.semantic_encoder.calibrate_transition_depth()
    history = trainer.run_all(train_ds, eval_ds, run_rl=True)

    summary = {
        "trainable_params": count_trainable_parameters(trainer.system),
        "calibrated_transition_depth": depth,
        "fl_scores_first_5": [round(x, 4) for x in fl_scores[:5]],
        "step1_retrieval_loss": [round(x, 4) for x in history.step1_retrieval_loss],
        "step1_qa_loss": [round(x, 4) for x in history.step1_qa_loss],
        "step2_ul_jsc_loss": [round(x, 4) for x in history.step2_ul_jsc_loss],
        "step3_dl_jsc_loss": [round(x, 4) for x in history.step3_dl_jsc_loss],
        "step4_e2e_loss": [round(x, 4) for x in history.step4_e2e_loss],
        "rl_first_reward": round(history.rl_episode_rewards[0], 4),
        "rl_last_reward": round(history.rl_episode_rewards[-1], 4),
        "eval_rouge_l": round(history.eval_rouge_l, 4),
        "eval_avg_delay_ms": round(history.eval_avg_delay_ms, 4),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
