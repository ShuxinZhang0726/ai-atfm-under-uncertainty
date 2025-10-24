from pathlib import Path

def test_repo_structure():
    assert Path('scripts/generate_toy_traffic.py').exists()
    assert Path('src/atfm_ai/sim.py').exists()
    assert Path('configs/rl_ppo_toy.yaml').exists()
