import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import numpy as np
import cv2
import argparse
import sys

class CompressedImageViewer(Node):
    def __init__(self, camera_id):
        super().__init__('compressed_image_viewer')
        topic_name = f'/camera{camera_id}/image_compressed'
        self.subscription = self.create_subscription(
            CompressedImage,
            topic_name,
            self.listener_callback,
            10
        )
        self.get_logger().info(f'Subscribed to {topic_name}')

    def listener_callback(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is not None:
            cv2.imshow("Compressed Image Stream", image)
            cv2.waitKey(1)
        else:
            self.get_logger().warn('Failed to decode image')

def main(args=None):
    parser = argparse.ArgumentParser(description='View compressed image stream from a camera topic.')
    parser.add_argument('camera', type=int, nargs='?', default=1,
                        help='Camera ID to subscribe to (e.g. 1 or 2). Default is 1.')
    parsed_args, unknown = parser.parse_known_args()

    rclpy.init(args=unknown)
    viewer = CompressedImageViewer(parsed_args.camera)
    try:
        rclpy.spin(viewer)
    except KeyboardInterrupt:
        pass
    finally:
        viewer.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()