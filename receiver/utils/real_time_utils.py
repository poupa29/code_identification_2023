import torch
import numpy as np
import matplotlib
import cv2
from dataloader.encodings import events_to_image


def event_formatting(xs, ys, ts, ps):
    """
    Reset sequence-specific variables.
    :param xs: [N] numpy array with event x location
    :param ys: [N] numpy array with event y location
    :param ts: [N] numpy array with event timestamp
    :param ps: [N] numpy array with event polarity ([0, 1])
    :return xs: [N] tensor with event x location
    :return ys: [N] tensor with event y location
    :return ts: [N] tensor with normalized event timestamp
    :return ps: [N] tensor with event polarity ([-1, 1])
    """

    xs = torch.from_numpy(xs.astype(np.float32))
    ys = torch.from_numpy(ys.astype(np.float32))
    ps = torch.from_numpy(ps.astype(np.float32)) * 2 - 1
    if ts.shape[0] > 0:
        ts = (ts - ts[0])  # subtract integers first, otherwise conversion to float leads to loss in precision and zero
        # division in the line 27
        ts = torch.from_numpy(ts.astype(np.float32))
        ts = ts / (ts[-1] - ts[0])
    else:
        ts = torch.from_numpy(ts.astype(np.float32))
    return xs, ys, ts, ps


def event_counts_to_image(event_cnt, color_scheme="green_red"):
    """
    Visualize the input events.
    :param event_cnt: [batch_size x 2 x H x W] per-pixel and per-polarity event count
    :param color_scheme: green_red/gray
    :return event_image: [H x W x 3] color-coded event image
    """
    pos = event_cnt[:, :, 0]
    neg = event_cnt[:, :, 1]
    pos_max = np.percentile(pos, 99)
    pos_min = np.percentile(pos, 1)
    neg_max = np.percentile(neg, 99)
    neg_min = np.percentile(neg, 1)
    max = pos_max if pos_max > neg_max else neg_max

    if pos_min != max:
        pos = (pos - pos_min) / (max - pos_min)
    if neg_min != max:
        neg = (neg - neg_min) / (max - neg_min)

    pos = np.clip(pos, 0, 1)
    neg = np.clip(neg, 0, 1)

    event_image = np.ones((event_cnt.shape[0], event_cnt.shape[1]))
    if color_scheme == "gray":
        event_image *= 0.5
        pos *= 0.5
        neg *= -0.5
        event_image += pos + neg

    elif color_scheme == "green_red":
        event_image = np.repeat(event_image[:, :, np.newaxis], 3, axis=2)
        event_image *= 0
        mask_pos = pos > 0
        mask_neg = neg > 0
        mask_not_pos = pos == 0
        mask_not_neg = neg == 0

        event_image[:, :, 0][mask_pos] = 0
        event_image[:, :, 1][mask_pos] = pos[mask_pos]
        event_image[:, :, 2][mask_pos * mask_not_neg] = 0
        event_image[:, :, 2][mask_neg] = neg[mask_neg]
        event_image[:, :, 0][mask_neg] = 0
        event_image[:, :, 1][mask_neg * mask_not_pos] = 0

    return event_image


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


def create_mask_encoding(xs, ys, ps, config):
    """
    Creates a per-pixel and per-polarity event count and average timestamp representation.
    :param xs: [N] tensor with event x location
    :param ys: [N] tensor with event y location
    :param ps: [N] tensor with event polarity ([-1, 1])
    :param config: config file (Yaml)
    :return [1 x H x W] event representation
    """

    event_mask = events_to_image(
        xs, ys, ps.abs(), sensor_size=config["loader"]["resolution"], accumulate=False
    )
    return event_mask.view((1, event_mask.shape[0], event_mask.shape[1]))


def flow_to_arrow_image(flows, _image, resolution_factor, stride=10, factor=5.0, patch_size=10):
    # construct artificial sweep image to debug
    image = _image.copy()
    mag = np.linalg.norm(flows, axis=2)
    maximal_mag = np.max(mag)
    if not np.isclose(maximal_mag, 0):
        factor /= maximal_mag
    else:
        factor = 0
    flow_x, flow_y = flows[:,:,0], flows[:,:,1]
    ang = np.arctan2(flow_y, flow_x) + 3.0/2.0 * np.pi * np.ones_like(flow_x)
    for x in range(stride, flow_x.shape[0], stride):
        for y in range(stride, flow_x.shape[1], stride):
            # get indices of biggest flow in 10x10 patch
            patch = mag[(x - patch_size // 2):(x + patch_size // 2), (y - patch_size // 2):(y + patch_size // 2)]
            x_ind, y_ind = np.unravel_index(np.argmax(patch), shape=patch.shape)
            x_glob = (x - patch_size // 2 + x_ind)
            y_glob = (y - patch_size // 2 + y_ind)

            x2 = int((x_glob + factor * mag[x_glob, y_glob] * np.cos(ang[x_glob, y_glob])) * resolution_factor[0])
            y2 = int((y_glob - factor * mag[x_glob, y_glob] * np.sin(ang[x_glob, y_glob])) * resolution_factor[1])
            if mag[x_glob, y_glob] > maximal_mag * 0.5: # TODO fix flow sparsity
                cv2.arrowedLine(image, pt1=(int(y_glob * resolution_factor[1]), int(x_glob* resolution_factor[0])), pt2=(y2, x2), color=(255, 255, 255), thickness=1,
                                tipLength=.3)

    return image
