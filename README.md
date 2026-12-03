# GreeterBot

A robotic arm that notices people walking by, turns to acknowledge them, gives them a moment of attention, and then rests. Built with Viam.

## What it does

GreeterBot is a control loop that connects three things Viam provides on one machine:

- `arm`: Viam's builtin fake (simulated) arm. One joint, joint 0, a base rotation in degrees.
- `cam`: the laptop's built-in webcam.
- `people_detector`: a vision service running the pre-trained EfficientDet (`effdet0`) TFLite model via an ML model service. Deployed from the Viam registry, no training required.

The loop runs at 10 Hz. Each tick it:

1. Asks the vision service for current person detections on the camera.
2. Picks the target: the most confident `person` boxes, then the largest box (the closest or most prominent person), and takes that box's center.
3. Maps the target's horizontal position to a base joint angle and commands the arm there, smoothly.
4. Holds attention on the person for 4 seconds with a small greeting gesture superimposed on the tracking angle, fading as the greeting expires. The gesture is chosen at random from wave, beckon, thumbs up, and devil horns (see below), and a matching voice line is spoken when the person is acquired. After the greeting the arm keeps tracking the person quietly while they linger.
5. Returns to a rest pose (0 degrees, facing forward) as soon as the 8-second session ends or the person leaves.

State machine: `rest` -> `holding` (greeting: 4s of the chosen gesture) -> `tracking` (follows quietly, total session 8s) -> `rest` (when the session ends or the person leaves). A person appearing out of rest triggers one greeting per arrival; a person who lingers in view is never re-greeted, because re-arm requires a confirmed person-empty frame after the session ends.

## The greeting gestures (built, one randomized)

Each session picks one gesture at random, prints it, and expresses it as a different motion signature on the single joint the fake arm has:

- wave: fast, wide side-to-side
- beckon: slow, gentle side-to-side, like a curled "come here"
- thumbs up: a single firm pulse
- devil horns: two quick jabs forward

A more sophisticated arm could implement more complex gestures that mimic real hand gestures.

Each gesture also has a matching spoken line, said out loud, in this case, by the Mac's built-in text-to-speech at the moment the person is acquired ("Hello there!", "Looking good!", "Rock on!"). The `speak()` helper shells out to macOS `say` fire-and-forget, so the control loop is never blocked by it, and on non-macOS systems it degrades to silence instead of erroring. A recorded voice track drops into the same one-line call (`afplay greeting.wav`).

This is in `gesture_offset()` in `greeter.py`, which the control loop calls once per tick during the greeting window. On the single-joint fake arm the "gesture" is necessarily just a wiggle with a distinct rhythm. The function is the slot where a real trajectory library drops in: on an arm with a wrist and a gripper (the SO-101, for instance), wave becomes a wrist oscillation with an open palm, beckon becomes repeated index-finger curls, thumbs up becomes gripper-close with a wrist raise, and the state machine does not change at all.

## Behavior variants considered but not built

The session model above is one point in a design space. Alternatives were considered and deliberately left out, in the spirit of a bounded evening session:

- **Greet multiple people**: the current build attends to one person at a time, and a second person arriving while the first lingers is not separately greeted (the re-arm requires an empty frame, and identity is unknown anyway). The multi-person version needs a tracker: match bounding boxes between ticks (nearest-center distance is enough), keep the greeting budget per track, and a new person's track starts its own session. Roughly 40 extra lines; the main risk is identity heuristics being fooled by people crossing paths.
- **Unbounded hold**: greet for as long as the person stays visible, with no session cap. Trivially easy, but the arm then commits to one person indefinitely, and the booth-staff premise of the requirements is that Greeter gives each passerby a moment and moves on. The 8-second cap keeps the attention bounded and predictable.
- **Greeting policies**: choosing the gesture by something smarter than random (how long the person lingers, whether they are new to the frame, or how far away they are) is a natural extension of the gesture randomizer.

On real hardware, person tracking IDs are the item that unlocks the first variant and the main quality jump: greet each passerby exactly once, and detect genuinely new arrivals while others linger.

## Interpretation: what "orient toward a person" means

The requirements state that the arm and the camera do not share a physical world, so an interpretation had to be chosen and defended.

**Camera placement assumption.** The camera is assumed to sit at the arm's base, looking outward in the same direction the arm faces. The only axis the greeter behavior actually needs is left-right, and this placement makes the camera's left-right axis and the arm's base rotation the same axis.

**Image-to-command mapping.** A detection is a bounding box in image pixels. Its horizontal center is normalized to 0.0 (left edge) through 1.0 (right edge). That value maps linearly to joint 0:

```
angle = (center_x - 0.5) * 2 * 90     # clamped to [-90, +90] degrees
```

Center of frame means face forward. Edges of frame mean full left or right sweep. This mapping was chosen because it is the simplest one that is defensible: it preserves direction (person on the left, arm points left), it is monotonic (the arm tracks smoothly as the person walks through frame), and it needs no calibration. Anything richer (for example a real 3D position) would require a depth estimate or a calibrated camera-to-arm transform, which a single-joint simulated arm cannot act on anyway.

**Jumping is prevented, not just mapped.** Two smoothing layers sit between a detection and an arm command: the loop closes only 35 percent of the remaining angle gap per tick, and a 5 degree dead zone suppresses small target jitter. Detector flicker therefore produces a gentle drift in the arm, not twitching.

## Behaviors based on the requirements, and where they live

- Orient toward a person: `choose_target()` picks the person, `angle_for()` maps position to angle.
- Hold so they feel acknowledged: 4 second `holding` phase with a randomly chosen greeting gesture (wave, beckon, thumbs up, or devil horns) on the base joint, plus its spoken voice line.
- Behave sensibly with nobody around: the arm returns to `REST_ANGLE_DEG` (0 degrees, facing forward) as soon as a session ends or the person is confirmed gone (half a second of debounce), and stays there until someone new arrives.
- Survive dropouts and flicker: `TARGET_DROP_TICKS` debounces blank frames before giving up on a person; smoothing (above) handles jitter while they are visible. On the arrival side, `MIN_PRESENT_TICKS` requires 0.3 seconds of continuous presence before a greeting fires, so one-frame ghost detections (low-confidence slivers at the frame edge) never trigger a hello. This gate exists because early testing greeted on single-frame blips that vanished a few ticks later; symmetry says debounce arrivals as well as departures.
- Never get stuck or crash: every computed angle is clamped to plus or minus 90 degrees, and the vision call, detection parsing, and every arm move are wrapped in try/except blocks that log and continue. A camera failure reads as an empty frame for one tick. The loop only exits on Ctrl-C, which parks the arm at rest before closing the connection.

## Beyond the single joint

The greeting gestures above are all expressed as base-rotation wiggles because the fake arm has one joint. The deliberate future work is the richer vocabulary those gestures stand for: a fingertip point, a palm-inclusive wave, a curled "come here" finger, a thumbs up for a good question, a thumbs down for whoever took the last coffee. :) Those need a wrist and a gripper to exist as hand shapes, which the real SO-101 has. They are scripted joint trajectories triggered during the hold phase, nothing more, so adding them does not change the control loop's structure. A playful policy variant: pick the thumbs down only for people who walk past without stopping.

## What I would do differently on a real arm

- Real kinematics: replace the linear pixels-to-degrees mapping with a real 3D position for the person (depth or stereo estimate) and inverse kinematics, with proper reachability checks rather than a one-joint clamp.
- Safety: joint velocity and acceleration limits, an estop path, and no motion through the space where booth visitors are standing.
- Calibration: a real camera-to-arm calibration instead of the same-axis assumption, since on hardware they never actually share an axis.
- Detection quality: person tracking IDs across frames, so each passerby is greeted exactly once rather than re-acknowledged.
- Deployment: move viam-server and the camera onto a headless Raspberry Pi or ZimaBoard mounted at the booth, so the greeter runs as a fixed fixture rather than a laptop setup. The script itself is unchanged; it connects over the network either way.

## Running it

Requirements: Python 3.10+, a Viam machine with the three resources above configured (fake arm named `arm`, webcam named `cam`, vision service named `people_detector`), and viam-server running on the machine with the webcam. The spoken greeting uses macOS `say`; on other systems Greeter runs identically, just silently.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # fill in your machine's API key, key ID, and address
                            # (from the machine's CONNECT tab in app.viam.com)
python -u greeter.py
```

Walk past the camera. State transitions print to the console and the joint angle is visible live in the Viam app's control tab and 3d scene.

`test_config.py` is a sanity check that connects and prints one round of detections and joint positions; run it first if anything in `greeter.py` misbehaves.

Sample log output (state transitions as they happen, plus a once-per-second telemetry line; emoji mark the phases and the randomly chosen gesture). The telemetry bar is the camera view left-to-right: P = where the person is, A = where the arm is aiming, X = locked on:

```
🤖 GreeterBot running. Walk past the camera. Ctrl-C to stop. 💤 at rest.
[tick 1] 🧍 person acquired -> holding (gesture: beckon 🫴, greeting 4.0s, session 8.0s)
[tick   1] 🫴 holding  |·······AP······| person center-right · aim    0.0deg
[tick   8] 🫴 holding  |········X······| person center-right · aim   21.4deg
[tick  15] 🫴 tracking |········X······| person center-right · aim   18.9deg
[tick 42] 🏠 session complete -> rest (no re-greet while this person stays in frame)
[tick  44] 💤 rest     |·······AP······| person center-right · aim    7.0deg
[tick 50] 🌫️ person gone -> rest
```

## Setup notes and troubleshooting

Recorded while building, in case it saves the reviewer time:

- SDK version caveat: with viam-sdk 0.85, `RobotClient.create(...)` seen in older docs does not exist. The working pattern is `RobotClient.Options.with_api_key(...)` plus `RobotClient.at_address(...)`. The machine's CONNECT tab in the app generates current, working boilerplate, and is the source of truth.
- The so101-arm Registry module's arm model named plain `arm` is for real SO-101 hardware and errors with "must specify port for serial communication". The builtin fake arm was used instead, which the requirements explicitly allow. Also: do not click "Set to defaults" on arm blocks; defaults assume real hardware.
- Detection coordinates are raw pixels, not 0..1 fractions. The first version of the mapping assumed normalized coordinates and, with no position logging, silently saturated at the +90 degree clamp for anyone in frame; it still "worked" visually because pinning at an extreme looks like motion. Adding a once-per-second telemetry line of target x, desired angle, and current angle exposed it immediately. Fix reads the frame size from `cam.get_images()` and normalizes. Lesson applied: log the actual numbers, not just state transitions.
- More SDK drift found while fixing the above: `cam.get_image()` no longer exists (use `get_images()`, whose `NamedImage` exposes `width`/`height` directly).
- macOS camera permission: viam-server was launched from iTerm, so macOS grants camera access to iTerm (the host app), and viam-server does not appear under System Settings > Privacy & Security > Camera. If the camera component opens but times out on every frame read, restart viam-server in the already-authorized terminal; a denial seems to be cached by the running process and a fresh process inherits the working grant.

## Feedback on the docs and SDK

- The docs-first `RobotClient.create` pattern and the app-generated snippet disagree with the current SDK; a version note on the docs pages would have saved a debugging cycle.
- The Registry's so101 module exposes its real (serial) arm model under the generic name `arm`, with the simulated variant under a different name. A "simulated / requires hardware" badge on module pages would have prevented the misstep.
- Once running, the overall flow (local viam-server + cloud config UI + SDK) works well. The config-block model made the camera and arm trivial; the vision service's two-block dependency (ML model service plus vision service referencing it) was the least discoverable part, and the app's inline error eventually pointed the right way.
