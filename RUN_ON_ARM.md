# Run the trained ACT policy on the SO-101 (Phase 4)

The policy was trained on Modal (app `so101-act-train`, workspace `jaidevtrumpet`) from
`JaidevShriram/JAGS_v0_testing` (31 episodes, task: *"Pick up the red block and place it
on the black rectangle"*, cameras `top` + `side` at 1280x720 @ 30fps).

Run these on the machine the follower arm is plugged into (macOS/Linux, kit checked out).

## 1. Get the checkpoint

From any machine logged into the `jaidevtrumpet` Modal workspace (`modal setup` if not):

```bash
modal volume get so101-checkpoints JAGS_v0_testing/checkpoints/last/pretrained_model ./act_checkpoint
```

Or copy the `act_checkpoint/` folder from Shean's PC (`Desktop/hackathonjustACT/act_checkpoint`).

## 2. Find ports and cameras

```bash
pixi run check-cameras   # note which OpenCV index is the TOP camera and which is the SIDE camera
ls /dev/tty.usbmodem*    # the follower's serial port (macOS; /dev/ttyACM* on Linux)
```

The arm must already be calibrated via `pixi run calibrate-so100 follower` (that also
writes the LeRobot-format calibration lerobot-record needs). Use the same `--robot.id`
as in that calibrate call.

## 3. Run the policy (from the kit root)

Camera **names must stay `top` and `side`** (they match the dataset features the policy
was trained on) — only swap the `index_or_path` numbers to whatever check-cameras showed:

```bash
pixi run --environment export lerobot-record \
  --robot.type=so101_follower \
  --robot.port=<FOLLOWER_PORT> \
  --robot.id=<FOLLOWER_ID> \
  --robot.cameras="{ top: {type: opencv, index_or_path: <TOP_IDX>, width: 1280, height: 720, fps: 30}, side: {type: opencv, index_or_path: <SIDE_IDX>, width: 1280, height: 720, fps: 30}}" \
  --policy.path=./act_checkpoint \
  --dataset.repo_id=sheanrahman192/eval_pick_red_block \
  --dataset.single_task="Pick up the red block and place it on the black rectangle" \
  --dataset.num_episodes=5 \
  --dataset.push_to_hub=false
```

Expected: the follower arm attempts the pick-and-place on its own (no teleop input),
recording 5 evaluation episodes. Note this uses `lerobot-record` with `--policy.path`
(the kit's export env pins lerobot==0.4.2, which has no `lerobot-rollout`); the kit's
`deploy-policy` task is *not* usable here — it only talks to a New Theory MolmoAct2
endpoint, not a local checkpoint.

If the top/side indices are swapped the arm will behave nonsensically — double-check by
comparing each camera's view against the dataset videos on the Hub
(https://huggingface.co/datasets/JaidevShriram/JAGS_v0_testing).
