"""Sanity check: connect to the greeter machine, read arm joints + camera detections."""
import asyncio
import os

from dotenv import load_dotenv
from viam.robot.client import RobotClient
from viam.components.arm import Arm
from viam.services.vision import VisionClient

load_dotenv()

MACHINE_ADDRESS = os.environ["VIAM_MACHINE_ADDRESS"]
API_KEY = os.environ["VIAM_API_KEY"]
API_KEY_ID = os.environ["VIAM_API_KEY_ID"]


async def connect() -> RobotClient:
    opts = RobotClient.Options.with_api_key(api_key=API_KEY, api_key_id=API_KEY_ID)
    return await RobotClient.at_address(MACHINE_ADDRESS, opts)


async def main():
    async with await connect() as robot:
        print("CONNECTED")
        print("RESOURCES:", [r.name for r in robot.resource_names])

        arm = Arm.from_robot(robot, "arm")
        joints = await arm.get_joint_positions()
        print("ARM JOINTS (degrees):", joints.values)

        detector = VisionClient.from_robot(robot, "people_detector")
        dets = await detector.get_detections_from_camera("cam")
        if not dets:
            print("DETECTION: (none in frame)")
        for d in dets:
            print(f"DETECTION: {d.class_name} conf={d.confidence:.2f} "
                  f"box=({d.x_min:.0f},{d.y_min:.0f})-({d.x_max:.0f},{d.y_max:.0f})")


if __name__ == "__main__":
    asyncio.run(main())
