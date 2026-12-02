"""
GreeterBot: a control loop that points a simulated arm at people walking past.

Mental model (documented in README):
- The camera is assumed to sit at the arm's base, looking outward in the same
  direction the arm "faces". Both share one axis we care about: left-right.
- A detection is a bounding box in image coordinates. Its horizontal center,
  normalized to 0..1 across the image, maps linearly to joint 0 (the base
  rotation): left edge of frame -> -90 deg, right edge -> +90 deg.
- The loop runs ~10x/second. It debounces flickery detections, holds on a
  person long enough for them to feel acknowledged, and returns to a rest
  pose when nobody is around.
"""
import asyncio
import os
import random
import subprocess
import time

from dotenv import load_dotenv
from viam.robot.client import RobotClient
from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.services.vision import VisionClient

load_dotenv()

MACHINE_ADDRESS = os.environ["VIAM_MACHINE_ADDRESS"]
API_KEY = os.environ["VIAM_API_KEY"]
API_KEY_ID = os.environ["VIAM_API_KEY_ID"]

# ---- Tunable behavior constants -------------------------------------------------
LOOP_HZ = 10                 # control loop rate
CONFIDENCE_THRESHOLD = 0.5   # ignore weak detections
MAX_ANGLE_DEG = 90           # joint 0 clamp; "not getting stuck" for a 1-joint arm
REST_ANGLE_DEG = 0           # neutral pose when nobody is around
DEAD_ZONE_DEG = 5           # don't twitch for tiny target changes
SMOOTHING = 0.35             # 0..1; fraction of gap closed per tick (low = smooth)
TARGET_DROP_TICKS = 5        # frames a target may vanish before we call it "gone"
MIN_PRESENT_TICKS = 3        # frames a person must persist before we greet
                             # (anti-blip gate: no hello to one-frame ghosts)
HOLD_SECONDS = 4.0           # greeting portion of a session (gesture phase)
SESSION_SECONDS = 8.0        # total time to attend to one person, then rest
WIGGLE_AMPLITUDE_DEG = 8     # gesture amplitude during the greeting phase
GESTURES = ["wave 👋", "beckon 🫴", "thumbs up 👍", "devil horns 🤘"]
# Voice line per gesture, spoken aloud by macOS `say` when a person is acquired
VOICE_LINES = {
    "wave 👋": "Hello there!",
    "beckon 🫴": "Hey, come check this out!",
    "thumbs up 👍": "Looking good!",
    "devil horns 🤘": "Rock on!",
}
WIGGLE_HZ = 1.5


async def connect() -> RobotClient:
    opts = RobotClient.Options.with_api_key(api_key=API_KEY, api_key_id=API_KEY_ID)
    return await RobotClient.at_address(MACHINE_ADDRESS, opts)


def speak(text: str) -> None:
    """Say the greeting out loud, macOS only, fire-and-forget.

    Uses the built-in `say` CLI (zero dependencies, offline). Launches and
    returns immediately so the control loop is never blocked by TTS. On
    non-macOS, or if `say` is missing, this is a no-op; audio is a garnish,
    never a dependency. A recorded voice track would drop in the same way
    (e.g. `afplay greeting.wav`).
    """
    try:
        subprocess.Popen(["say", "-v", "Daniel", text],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f"(no voice: {e})")


def choose_target(detections, frame_w, frame_h):
    """Pick the person to greet: the largest box (closest/most prominent).

    Returns (center_x, center_y, detection) with centers normalized to 0..1,
    or None. The raw detection is kept so the log can echo the exact box
    (class, confidence, pixel coordinates) the choice was made from.
    """
    people = [d for d in detections
              if d.class_name.lower() in ("person", "people")
              and d.confidence >= CONFIDENCE_THRESHOLD]
    if not people:
        return None
    best = max(people, key=lambda d: (d.x_max - d.x_min) * (d.y_max - d.y_min))
    cx = (best.x_min + best.x_max) / 2.0 / frame_w
    cy = (best.y_min + best.y_max) / 2.0 / frame_h
    return cx, cy, best


def clamp(angle: float) -> float:
    """Keep joint commands inside the reachable range so we never 'get stuck'."""
    return max(-MAX_ANGLE_DEG, min(MAX_ANGLE_DEG, angle))


def angle_for(cx: float) -> float:
    """Map horizontal position in the image (0..1) to base joint angle.

    Center of frame -> 0 deg (arm facing forward), edges -> +/- 90 deg.
    """
    return clamp((cx - 0.5) * 2.0 * MAX_ANGLE_DEG)


def gesture_offset(gesture: str, t: float, holding_remaining: float) -> float:
    """Angle offset for the greeting gesture, in degrees.

    The fake arm has one joint, so every "gesture" here is expressed as a
    different wiggle signature on that joint:
      - wave:     fast, wide side-to-side (2.5 Hz, full amplitude)
      - beckon:   slow, gentle side-to-side (1.5 Hz), like a curled "come here"
      - thumbs up: a single firm pulse, one overshoot forward and back

    STUB / future work: on hardware with a wrist and a gripper (e.g. the real
    SO-101), each gesture becomes a scripted multi-joint trajectory instead:
    a palm wave = wrist oscillation, beckon = index finger curls, thumbs up =
    gripper close + wrist raise. The control loop already calls this function
    once per tick during the greeting window, so a real trajectory library
    drops in here without touching the state machine.
    """
    frac = max(0.0, holding_remaining) / HOLD_SECONDS  # fades out over the greeting
    progress = 1.0 - frac  # 0 -> 1 across the greeting window
    kind = gesture.split()[0]  # strip the emoji: "wave 👋" -> "wave"
    if kind == "wave":
        return WIGGLE_AMPLITUDE_DEG * frac * (2 * ((t * 2.5) % 1.0) - 1)
    if kind == "thumbs":
        # one pulse only: a triangular bump over the first third of the greeting
        p = min(progress / 0.35, 1.0)
        return WIGGLE_AMPLITUDE_DEG * (p if p < 0.5 else 1.0 - p) * 2.0
    if kind == "devil":
        # two quick firm jabs forward, early in the greeting
        def bump(p, peak):
            return max(0.0, 1.0 - abs(p - peak) / 0.10)
        return WIGGLE_AMPLITUDE_DEG * 1.5 * max(
            bump(progress, 0.15), bump(progress, 0.45))
    if kind == "beckon":
        # slow gentle sway (the original signature)
        return (WIGGLE_AMPLITUDE_DEG * 0.75) * frac * (2 * ((t * 1.5) % 1.0) - 1)
    # unknown gesture: no motion rather than an accidental sway
    return 0.0


def zone_label(pos01: float) -> str:
    """Plain-words position across the frame: 'far left' .. 'far right'."""
    labels = ["far left", "left", "center-left", "center", "center-right",
              "right", "far right"]
    return labels[min(int(pos01 * len(labels)), len(labels) - 1)]


def frame_bar(cx: "float | None", aim: "float | None", width: int = 15) -> str:
    """ASCII picture of the frame: P = person, A = arm aim, X = overlap."""
    cells = ["·"] * width
    if aim is not None:
        idx = int((aim + MAX_ANGLE_DEG) / (2 * MAX_ANGLE_DEG) * (width - 1))
        cells[idx] = "A"
    if cx is not None:
        idx = int(cx * (width - 1))
        if cells[idx] == "A":
            cells[idx] = "X"
        else:
            cells[idx] = "P"
    return "|" + "".join(cells) + "|"


async def main():
    robot = await connect()
    arm = Arm.from_robot(robot, "arm")
    detector = VisionClient.from_robot(robot, "people_detector")

    # Detections come back in raw pixels; get the frame size once so we can
    # normalize box positions to 0..1.
    cam = Camera.from_robot(robot, "cam")
    images, _ = await cam.get_images()
    frame_w, frame_h = images[0].width, images[0].height
    print(f"Camera resolution: {frame_w}x{frame_h}")

    current_angle = 0.0
    next_report = 0.0
    target_lost_ticks = 0
    target_present_ticks = 0  # consecutive frames with someone visible
    phase = "rest"            # rest | holding | tracking
    gesture = None            # which greeting gesture this session uses
    hold_until = 0.0          # end of the greeting (wiggle) window
    session_until = 0.0       # end of the whole attention session
    session_ended_at = None   # when the last session ended
    last_absent_at = None     # when the frame was last confirmed person-empty
    tick = 0

    print("🤖 GreeterBot running. Walk past the camera. Ctrl-C to stop. 💤 at rest.")
    print("Telemetry legend: |..P..A..| is the camera view left-to-right;")
    print("  P = where the person is, A = where the arm is aiming. X = both together.")
    try:
        while True:
            tick += 1
            # ---- 1. Sense: get current person detections ---------------------
            try:
                dets = await detector.get_detections_from_camera("cam")
            except Exception as e:
                # Camera read blipped; treat as "nothing visible", keep looping.
                print(f"[tick {tick}] vision unavailable: {e}")
                await asyncio.sleep(1 / LOOP_HZ)
                continue

            # hazards of vision: queries may fail or return junk; the loop
            # itself must survive either way, which is why detection dicts are
            # accessed defensively.
            target = None
            try:
                target = choose_target(dets or [], frame_w, frame_h)
            except Exception as e:
                print(f"[tick {tick}] malformed detection: {e}")

            # ---- 2. State machine ------------------------------------------------
            # One bounded "session" per passerby:
            #   rest --(person appears)--> holding (greet, 1.5s wiggle)
            #        --(greeting done)---> tracking (follow them quietly)
            #        --(SESSION_SECONDS)--> rest
            # Re-acquisition after a session requires a confirmed person-empty
            # frame (>= TARGET_DROP_TICKS with nobody) AFTER the session ended,
            # so a person who lingers in view is never re-greeted. A single
            # bounding box can't identify *who* returned, so "left the frame
            # and came back" counts as a new passerby.
            now = time.time()
            if target is not None:
                target_lost_ticks = 0
                target_present_ticks += 1
                if phase == "rest":
                    absent_since_last_session = (
                        session_ended_at is None
                        or (last_absent_at is not None
                            and last_absent_at >= session_ended_at)
                    )
                    if absent_since_last_session and \
                            target_present_ticks >= MIN_PRESENT_TICKS:
                        phase = "holding"
                        gesture = random.choice(GESTURES)
                        hold_until = now + HOLD_SECONDS
                        session_until = now + SESSION_SECONDS
                        det = target[2]  # raw winning detection, as the SDK returns it
                        print(f"[tick {tick}] 🧍 person acquired -> holding "
                              f"(gesture: {gesture}, greeting {HOLD_SECONDS}s, "
                              f"session {SESSION_SECONDS}s) "
                              f"det: {det.class_name} {det.confidence:.2f} "
                              f"({det.x_min:.0f},{det.y_min:.0f})-({det.x_max:.0f},{det.y_max:.0f})")
                        speak(VOICE_LINES.get(gesture, "Hey there!"))
                elif phase == "holding" and now > hold_until:
                    phase = "tracking"
                    print(f"[tick {tick}] 🎯 greeting done -> tracking")
                elif phase in ("holding", "tracking") and now > session_until:
                    phase = "rest"
                    session_ended_at = now
                    print(f"[tick {tick}] 🏠 session complete -> rest "
                          f"(no re-greet while this person stays in frame)")
            else:
                target_lost_ticks += 1
                target_present_ticks = 0
                if target_lost_ticks == TARGET_DROP_TICKS:
                    last_absent_at = now
                    if phase != "rest":
                        phase = "rest"
                        session_ended_at = now
                        print(f"[tick {tick}] 🌫️ person gone -> rest")

            # ---- 3. Decide the desired angle -----------------------------------
            desired = current_angle
            if target is not None and phase in ("holding", "tracking"):
                desired = angle_for(target[0])
                if phase == "holding":
                    # superimpose the greeting gesture on the tracking angle
                    desired = clamp(desired + gesture_offset(
                        gesture, time.time(), hold_until - time.time()))
            elif phase == "rest":
                # Session over (or nobody around): head home.
                desired = REST_ANGLE_DEG

            # ---- 4. Move: smooth toward the desired angle ---------------------
            # Report position telemetry once per second so the log shows the
            # arm actually tracking, not just state changes.
            if time.time() >= next_report:
                next_report = time.time() + 1.0
                pe = {"rest": "💤", "tracking": "🎯"}.get(phase) \
                    or (gesture.split()[-1] if gesture else "🤖")
                where = (f"person {zone_label(target[0])}" if target
                         else "nobody in frame")
                # Echo the arm's authoritative joint readback (per the
                # exercise's own printout: detections + current joint positions)
                try:
                    joints = await arm.get_joint_positions()
                    jt = "[" + ", ".join(f"{v:.1f}" for v in joints.values) + "]"
                except Exception:
                    jt = "(unreadable)"
                print(f"[tick {tick:4d}] {pe} {phase:8s} "
                      f"{frame_bar(target[0] if target else None, current_angle)} "
                      f"{where} · aim {current_angle:6.1f}deg · joints {jt}")
            if abs(desired - current_angle) > DEAD_ZONE_DEG:
                next_angle = current_angle + SMOOTHING * (desired - current_angle)
                try:
                    from viam.components.arm import JointPositions
                    joints = await arm.get_joint_positions()
                    values = list(joints.values) or [0.0]
                    values[0] = next_angle
                    await arm.move_to_joint_positions(
                        JointPositions(values=values))
                    current_angle = next_angle
                except Exception as e:
                    # Never crash on arm errors (unreachable pose, timeout, etc.)
                    print(f"[tick {tick}] arm move skipped: {e}")

            await asyncio.sleep(1 / LOOP_HZ)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        try:
            from viam.components.arm import JointPositions
            await arm.move_to_joint_positions(JointPositions(values=[REST_ANGLE_DEG]))
        except Exception:
            pass
        await robot.close()


if __name__ == "__main__":
    asyncio.run(main())
