from __future__ import annotations
from types import SimpleNamespace
import numpy as np
from .angles import FPS, resultant, to_frame, wrap_angle
HEADING_GROUPS = ("same heading", "faces left", "opposite", "faces right")


def heading_group(relative_heading):
    return np.select([np.abs(relative_heading) < np.pi / 4, (relative_heading >= np.pi / 4) & (relative_heading < 3 * np.pi / 4),
                      np.abs(relative_heading) > 3 * np.pi / 4], [0, 1, 2], 3)


def two_animals(resident_keypoints, intruder_keypoints, neck_index):
    """per frame: both shapes in their own frames, each center in the other's frame, relative heading h = intruder -
    resident angle (rad), heading group"""
    resident_centroid, intruder_centroid = resident_keypoints.mean(1), intruder_keypoints.mean(1)
    resident_angle = np.arctan2(*(resident_keypoints[:, neck_index] - resident_centroid)[:, ::-1].T)
    intruder_angle = np.arctan2(*(intruder_keypoints[:, neck_index] - intruder_centroid)[:, ::-1].T)
    relative_heading = wrap_angle(intruder_angle - resident_angle)
    return SimpleNamespace(resident=to_frame(resident_keypoints - resident_centroid[:, None], resident_angle[:, None]),
                           intruder=to_frame(intruder_keypoints - intruder_centroid[:, None], intruder_angle[:, None]),
                           intruder_in_resident=to_frame(intruder_centroid - resident_centroid, resident_angle),
                           resident_in_intruder=to_frame(resident_centroid - intruder_centroid, intruder_angle),
                           heading=relative_heading, group=heading_group(relative_heading))


def group_summary(geometry, frames):
    """the given frames of two_animals() in the resident's frame: the mean shapes (the intruder's at its mean position and heading),
    the intruder centres and the R of the intruder's bearing"""
    intruder_positions = geometry.intruder_in_resident[frames]
    mean_heading = resultant(geometry.heading[frames])[1]
    rotation = np.array([[np.cos(mean_heading), -np.sin(mean_heading)], [np.sin(mean_heading), np.cos(mean_heading)]])
    return dict(resident=geometry.resident[frames].mean(0),
                intruder=geometry.intruder[frames].mean(0) @ rotation.T + intruder_positions.mean(0), dots=intruder_positions,
                position_R=resultant(np.arctan2(intruder_positions[:, 1], intruder_positions[:, 0]))[0])


def kinematics(resident_keypoints, intruder_keypoints, neck_index, hip_indices, tail_index, fps=FPS):
    """per frame of a session (px, px/s)"""
    def central_difference(series):
        velocity = np.full_like(series, np.nan)
        velocity[1:-1] = (series[2:] - series[:-2]) / 2 * fps
        return velocity

    resident_centroid, intruder_centroid = resident_keypoints.mean(1), intruder_keypoints.mean(1)
    resident_velocity, intruder_velocity = central_difference(resident_centroid), central_difference(intruder_centroid)
    resident_to_intruder = intruder_centroid - resident_centroid
    distance = np.linalg.norm(resident_to_intruder, axis=1)
    toward_intruder = resident_to_intruder / (distance[:, None] + 1e-9)
    body_axis = resident_keypoints[:, neck_index] - resident_centroid
    body_axis /= np.linalg.norm(body_axis, axis=1, keepdims=True) + 1e-9
    hip_midpoint = resident_keypoints[:, list(hip_indices)].mean(1)
    return dict(distance=distance, chase=np.sum(resident_velocity * toward_intruder, 1), flee=np.sum(intruder_velocity * toward_intruder, 1),
                speed=np.linalg.norm(resident_velocity, axis=1),
                neck=np.sum((resident_keypoints[:, neck_index] - hip_midpoint) * body_axis, 1),
                tail=np.sum((resident_keypoints[:, tail_index] - hip_midpoint) * body_axis, 1))
