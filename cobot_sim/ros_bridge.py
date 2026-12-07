"""Optional ROS 2 Jazzy telemetry for a Cobot simulation rollout."""
from .policy import CAMERAS


class RosTelemetry:
    def __init__(self, domain_id):
        import rclpy
        from builtin_interfaces.msg import Time
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Image, JointState

        if not 1 <= domain_id <= 232:
            raise ValueError("Use a nondefault, isolated ROS domain between 1 and 232")
        self.rclpy = rclpy
        self.context = rclpy.Context()
        rclpy.init(args=[], context=self.context, domain_id=domain_id)
        self.node = rclpy.create_node("rollout_telemetry", namespace="/cobot_sim", context=self.context)
        self.clock = self.node.create_publisher(Clock, "clock", 5)
        self.joints = self.node.create_publisher(JointState, "joint_states", 5)
        self.images = {name: self.node.create_publisher(Image, f"{name}/image_raw", 2) for name in CAMERAS}
        self.types = Time, Clock, Image, JointState

    def send(self, tick, fps, names, joints, images):
        Time, Clock, Image, JointState = self.types
        seconds, nanos = divmod(tick * 1_000_000_000 // fps, 1_000_000_000)
        stamp = Time(sec=seconds, nanosec=nanos)
        self.clock.publish(Clock(clock=stamp))
        message = JointState(name=list(names), position=[float(value) for value in joints])
        message.header.stamp = stamp
        message.header.frame_id = "footprint"
        self.joints.publish(message)
        for name, publisher in self.images.items():
            frame = images[name]
            height, width, _ = frame.shape
            rgb = Image(height=height, width=width, encoding="rgb8", is_bigendian=0, step=width * 3,
                        data=frame.tobytes())
            rgb.header.stamp = stamp
            rgb.header.frame_id = name + "_optical_frame"
            publisher.publish(rgb)

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown(context=self.context)
