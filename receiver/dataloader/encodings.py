"""
Adapted from Monash University https://github.com/TimoStoff/events_contrast_maximization
"""

import numpy as np
import torch


def binary_search_array(array, x, left=None, right=None, side="left"):
    """
    Binary search through a sorted array.
    """

    left = 0 if left is None else left
    right = len(array) - 1 if right is None else right
    mid = left + (right - left) // 2

    if left > right:
        return left if side == "left" else right

    if array[mid] == x:
        return mid

    if x < array[mid]:
        return binary_search_array(array, x, left=left, right=mid - 1)

    return binary_search_array(array, x, left=mid + 1, right=right)


def events_to_image(xs, ys, ps, sensor_size=(180, 240), accumulate=True):
    """
    Accumulate events into an image.
    """

    device = xs.device
    img_size = list((480,640))
    img = torch.zeros(img_size).to(device)

    if xs.dtype is not torch.long:
        xs = xs.long().to(device)
    if ys.dtype is not torch.long:
        ys = ys.long().to(device)
    img.index_put_((ys, xs), ps, accumulate=accumulate)
    

    return img


def events_to_voxel(xs, ys, ts, ps, num_bins, sensor_size=(180, 240), round_ts=False):
    """
    Generate a voxel grid from input events using temporal bilinear interpolation.
    """

    assert len(xs) == len(ys) and len(ys) == len(ts) and len(ts) == len(ps)

    voxel = []
    ts = ts * (num_bins - 1)

    if round_ts:
        ts = torch.round(ts)

    zeros = torch.zeros(ts.size())
    for b_idx in range(num_bins):
        weights = torch.max(zeros, 1.0 - torch.abs(ts - b_idx))
        voxel_bin = events_to_image(xs, ys, ps * weights, sensor_size=sensor_size)
        voxel.append(voxel_bin)

    return torch.stack(voxel)


def events_to_polarity_voxel(xs, ys, ts, ps, num_bins, sensor_size=(180, 240), round_ts=False):
    """
    Generate a voxel grid from input events using temporal bilinear interpolation.
    """
    assert len(xs) == len(ys) and len(ys) == len(ts) and len(ts) == len(ps)

    mask_pos = ps.clone()
    mask_neg = ps.clone()
    mask_pos[ps < 0] = 0
    mask_neg[ps > 0] = 0

    voxel_p = []
    voxel_n = []
    ts = ts * (int(num_bins/2) - 1)

    if round_ts:
        ts = torch.round(ts)

    zeros = torch.zeros(ts.size())
    for b_idx in range(int(num_bins/2)):
        weights = torch.max(zeros, 1.0 - torch.abs(ts - b_idx))
        voxel_p.append(events_to_image(xs, ys, ps * weights * mask_pos, sensor_size=sensor_size))
        voxel_n.append(events_to_image(xs, ys, ps * weights * mask_neg, sensor_size=sensor_size))

    return torch.cat([torch.stack(voxel_p), torch.stack(voxel_n)])


def events_to_channels(xs, ys, ps, sensor_size=(180, 240)):
    """
    Generate a two-channel event image containing per-pixel event counters.
    """

    assert len(xs) == len(ys) and len(ys) == len(ps)

    mask_pos = ps.clone()
    mask_neg = ps.clone()
    mask_pos[ps < 0] = 0
    mask_neg[ps > 0] = 0

    pos_cnt = events_to_image(xs, ys, ps * mask_pos, sensor_size=sensor_size)
    neg_cnt = events_to_image(xs, ys, ps * mask_neg, sensor_size=sensor_size)

    return torch.stack([pos_cnt, neg_cnt])


def get_hot_event_mask(event_rate, idx, max_px=100, min_obvs=5, max_rate=0.8):
    """
    Returns binary mask to remove events from hot pixels.
    :param: event_rate: [H x W] event rate tensor
    :param: idx: integer count for number of observations
    :param: max_px: maximal number of hot pixels
    :param: min_obvs: minimal number of observations needed to mask pixel as hot
    :param: max_rate: rate above which a pixel is masked hot
    :return [H x W] binary mask
    """

    mask = torch.ones(event_rate.shape).to(event_rate.device)
    if idx > min_obvs:
        for i in range(max_px):
            argmax = torch.argmax(event_rate)
            index = (argmax // event_rate.shape[1], argmax % event_rate.shape[1])
            if event_rate[index] > max_rate:
                event_rate[index] = 0
                mask[index] = 0
            else:
                break
    return mask
