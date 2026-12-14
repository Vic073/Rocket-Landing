# Lunar Lander: Reward Shaping, Reward Hacking and a Fix

I trained a PPO agent to land the rocket in Gymnasium's `LunarLander-v3`, then wrote my own reward on top of the built-in one to see how the reward I choose changes what the agent learns. I broke it on purpose with a reward that invites hovering, then fixed it.

The project follows Hari's ([@harixganesh](https://x.com/harixganesh)) guide, "Training an AI to land a rocket with reward shaping". All code, numbers and conclusions below come from my own runs on a CPU laptop.

## Results

Every model was trained for 1,000,000 steps and evaluated the same way: 100 episodes on the **plain game** (my reward wrappers switched off), deterministic actions, with the start seed fixed at 123. Scores are the game's original reward, where 200 or more counts as "solved". "At limit" means the episode ran to the 1,000-frame cutoff without ending.

| Variant | Seed 0 | Seed 1 | Seed 2 | Mean score | Mean length | At limit |
|---|---|---|---|---|---|---|
| Baseline (built-in reward) | 183.0 | 253.3 | 133.9 | **190.1** | 377 | 23 / 300 |
| Fixed (improvement reward + fee) | 169.1 | 241.7 | 204.9 | **205.2** | 372 | 19 / 300 |
| Hover exploit (+1 per frame) | -31.9 | 158.8 | 157.3 | **94.7** | 670 | 100 / 300 |
| Time penalty (-0.05 per frame) | 150.0 | not run | not run | single seed only | | |

### What the results show

1. **The hover exploit can wreck training.** In seed 0 the agent learned to float: 86 of 100 evaluation episodes ran to the frame limit, and the score fell to -31.9. While training, the agent was collecting the bonus and looked successful. With the bonus switched off it was failing.
2. **The exploit did not appear in every seed.** Seeds 1 and 2 still learned to land (about 158 each). So the accurate claim is that the bonus caused severe hovering in 1 of 3 seeds, not in all of them.
3. **Episode length separates the exploit most clearly.** Every hover-exploit run (944, 512, 554 frames) is longer than every baseline run (max 465) and every fixed run (max 412), even where scores overlap.
4. **The fix matches the baseline and never hovered.** It scored higher than the hover variant in all 3 seed pairs. Its mean of 205 versus the baseline's 190 is not a meaningful difference, because the baseline alone ranges from 134 to 253 across seeds.
5. **Seed variance is large.** Changing only the random seed moved the baseline by about 120 points. Single-run comparisons would have been misleading, which is why I ran three seeds.

## The three reward designs

All wrappers are in `reward_wrappers.py` and sit between the game and PPO. `Monitor` goes inside the wrapper so the logged `ep_rew_mean` is always the game's original score and stays comparable across variants.

**Time penalty.** Subtract a small fixed cost every frame so waiting is never free.

**Hover exploit (the broken reward).** Add +1 each frame the rocket is upright and slow (`|angle| < 0.3`, `|vx| < 0.5`, `|vy| < 0.5`). Landing ends the episode and stops the payments, so staying in the air can pay more than landing.

**Fix.** Reward the *change* in how upright and slow the rocket is instead of paying for sitting in a good state, and charge a small fee per frame. Hovering gains nothing, so the only way to earn the shaping reward is to actually improve, which means landing. The shaping term uses PPO's discount factor (`gamma = 0.99`), which keeps it in the potential-based form that is known not to change which behavior is best.

Settings used: `weight = 10.0`, `fee = 0.05`.

## Run it yourself

```bash
python -m venv .venv
source .venv/Scripts/activate        # on mac/linux: .venv\bin\activate
pip install -r requirements.txt

python random_agent.py                  # watch a random agent crash

python train_baseline.py 0              # seed is the command-line argument
python train_hover_exploit.py 0
python train_fixed.py 0
python train_time_penalty.py            # seed 0 only

python evaluate_all.py ppo_baseline_seed0 ppo_fixed_seed0
python record.py                        # edit the model name inside the file
```

On a CPU, one 1M-step run took roughly 30 to 70 minutes. Model files and raw videos are not committed (see `.gitignore`), so run the training scripts to regenerate them. My seed 0 models were trained before the seed argument was added, so those were saved without a `_seed0` suffix.

## Clips

Short recordings in `clips/`:

- `baseline.mp4`: the baseline model landing.
- `train_fixed.mp4`: the fixed model landing.
- `hover_exploit-episode-0.mp4` and `hover_exploit-episode-1.mp4`: the seed 0 hover-exploit model. The rocket hovers instead of landing, and the two recorded episodes scored 107.1 and -66.3 on the original reward.

## Limitations

- **Small sample.** Three seeds per variant, 1M steps each. The differences between baseline and fixed are within seed-to-seed noise.
- **The time penalty has one seed.** Its result is inconclusive.
- **The fix changes two things at once** (the improvement term and the per-frame fee). I did not test which part matters, or whether either alone would prevent hovering.
- **The cause of the longer episodes in the non-hovering exploit seeds is untested.** The bonus rewards slow descents, so lingering is a plausible reason, but I did not verify it.
- **No tuning.** The weight, fee and the "upright and slow" thresholds are first guesses.
- **Some failures remain.** Roughly 1 in 15 episodes still never ends in the baseline and the fixed variant, and the high spread across episodes shows an occasional bad attempt in both.
- **Evaluation uses one fixed start seed (123)**, so all models face the same starting conditions, but that is a narrower test than fresh random starts.

## Setup

Python 3.10 or newer, Gymnasium with Box2D, Stable-Baselines3 (which brings PyTorch), and `moviepy` for recording. If the Box2D install fails with an error mentioning "swig", install `swig` first.
