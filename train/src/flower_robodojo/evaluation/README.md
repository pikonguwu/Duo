# RoboDojo rollout

Use the benchmark and XPolicyLab revisions in [source provenance](../../../docs/provenance.md). The policy launch scripts expect the official directory structure. Copy the policy directory into the benchmark's `XPolicyLab/policy/` folder. Install this release in the policy environment and make the two named conda environments available to the runner. The checkpoint argument below names the directory containing `final.pt`.

```bash
cp -R "$DUO/src/flower_robodojo/evaluation/FlowerLarge" XPolicyLab/policy/
export DUO_FLORENCE=/path/to/Florence-2-large
bash scripts/robodojo.sh benchmark --policy-dir "$PWD/XPolicyLab/policy/FlowerLarge" \
  --ckpt /path/to/robodojo-duo/checkpoints --policy-env flower-policy --eval-env robodojo \
  --env-cfg arx_x5 --action-type joint --eval-num native --seed 0 \
  --policy-gpu 0 --env-gpu 1 --run-id duo-seed0
```

Native counts distribute 50 episodes per base task across 54 configurations. Twelve tasks have standard and randomized configurations of 25 episodes each. The other 30 have 50 episodes each. The resulting single-seed denominator is 2,100. Use the official benchmark summary to aggregate success, score and capability metrics.

## TwinVLA

Run checkpoint 47,713 in the recovered RoboDojo checkout with its `TwinVLA_Final47713` policy directory and matching simulation and policy environments. The adapter takes three RGB views and absolute end-effector state. It executes 20 actions per observation with a guidance scale of 1.5. Set `TWIN_RUN` to the root of the recovered experiment, which contains `repos/`, `envs/` and `checkpoint-00047713/`.

```bash
cd "$TWIN_RUN/repos/RoboDojo"
bash scripts/robodojo.sh benchmark --policy-dir "$PWD/XPolicyLab/policy/TwinVLA_Final47713" \
  --ckpt final47713 --policy-env "$TWIN_RUN/envs/policy-cu128-v1" \
  --eval-env "$TWIN_RUN/envs/robodojo-sim-5.1" --env-cfg arx_x5 --action-type ee \
  --eval-num native --seed 0 --policy-gpu-ids 0,2,4,6 --env-gpu-ids 1,3,5,7 \
  --run-id twinvla-final47713-seed0
```
