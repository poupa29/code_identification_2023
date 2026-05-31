import numpy as np
import matplotlib
import cv2


def flow_to_image(flow_x, flow_y):
    """
    Use the optical flow color scheme from the supplementary materials of the paper 'Back to Event
    Basics: Self-Supervised Image Reconstruction for Event Cameras via Photometric Constancy',
    Paredes-Valles et al., CVPR'21.
    :param flow_x: [H x W x 1] horizontal optical flow component
    :param flow_y: [H x W x 1] vertical optical flow component
    :return flow_rgb: [H x W x 3] color-encoded optical flow
    """
    flows = np.stack((flow_x, flow_y), axis=2)
    mag = np.linalg.norm(flows, axis=2)
    min_mag = np.min(mag)
    mag_range = np.max(mag) - min_mag

    ang = np.arctan2(flow_y, flow_x) + np.pi
    ang *= 1.0 / np.pi / 2.0

    hsv = np.zeros([flow_x.shape[0], flow_x.shape[1], 3])
    hsv[:, :, 0] = ang
    hsv[:, :, 1] = 1.0
    hsv[:, :, 2] = mag - min_mag
    if mag_range != 0.0:
        hsv[:, :, 2] /= mag_range

    flow_rgb = matplotlib.colors.hsv_to_rgb(hsv)
    return (255 * flow_rgb).astype(np.uint8)


def flowtensor_to_image(flow, gtflow, predicted_flow, NN_flow=None, px=600, py=600):
    # optical flow
    height, width = (flow.shape[-2], flow.shape[-1])
    # print(height, width)
    if flow is not None:
        flow = flow.detach()
        flow_npy = flow.cpu().numpy().transpose(0, 2, 3, 1).reshape((height, width, 2))
        flow_npy = flow_to_image(flow_npy[:, :, 0], flow_npy[:, :, 1])
        flow_npy = cv2.cvtColor(flow_npy, cv2.COLOR_RGB2BGR)
        cv2.namedWindow("Input Flow", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Input Flow", int(px), int(py))
        cv2.imshow("Input Flow", flow_npy)

    # optical flow
    if predicted_flow is not None:
        masked_window_flow = predicted_flow.detach()
        masked_window_flow_npy = masked_window_flow.cpu().numpy().transpose(0, 2, 3, 1).reshape((height, width, 2))
        masked_window_flow_npy = flow_to_image(
            masked_window_flow_npy[:, :, 0], masked_window_flow_npy[:, :, 1]
        )
        masked_window_flow_npy = cv2.cvtColor(masked_window_flow_npy, cv2.COLOR_RGB2BGR)
        cv2.namedWindow("Estimated Flow", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Estimated Flow", int(px), int(py))
        cv2.imshow("Estimated Flow", masked_window_flow_npy)

    # ground-truth optical flow
    if gtflow is not None:
        gtflow = gtflow.detach()
        gtflow_npy = gtflow.cpu().numpy().transpose(0, 2, 3, 1).reshape((height, width, 2))
        gtflow_npy = flow_to_image(gtflow_npy[:, :, 0], gtflow_npy[:, :, 1])
        gtflow_npy = cv2.cvtColor(gtflow_npy, cv2.COLOR_RGB2BGR)
        cv2.namedWindow("Ground-truth Flow", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Ground-truth Flow", int(px), int(py))
        cv2.imshow("Ground-truth Flow", gtflow_npy)

    # nearest neigbour upsampled flow
    if NN_flow is not None:
        NN_flow = NN_flow.detach()
        NN_flow_npy = NN_flow.cpu().numpy().transpose(0, 2, 3, 1).reshape((height, width, 2))
        NN_flow_npy = flow_to_image(NN_flow_npy[:, :, 0], NN_flow_npy[:, :, 1])
        NN_flow_npy = cv2.cvtColor(NN_flow_npy, cv2.COLOR_RGB2BGR)
        cv2.namedWindow("NN Flow", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("NN Flow", int(px), int(py))
        cv2.imshow("NN Flow", NN_flow_npy)
    cv2.waitKey(1)
