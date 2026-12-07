from __future__ import annotations
import numpy as np
FPS = 30.0


def unit_vector(vector):
    return vector / (np.linalg.norm(vector) + 1e-12)


def line_angle(first, second):
    """acute angle between the lines along two vectors, deg"""
    return float(np.degrees(np.arccos(min(abs(first @ second) / (np.linalg.norm(first) * np.linalg.norm(second)), 1.0))))


def direction_deg(vectors):
    """the direction of (..., 2) vectors in an animal's frame (x forward, y left)"""
    vectors = np.asarray(vectors)
    return np.degrees(np.arctan2(vectors[..., 1], vectors[..., 0]))


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def angular_velocity(heading, fps=FPS):
    """deg/s across each step of a heading series in rad"""
    return np.degrees(wrap_angle(np.diff(heading))) * fps


def to_frame(vectors, angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.stack([cosine * vectors[..., 0] + sine * vectors[..., 1], -sine * vectors[..., 0] + cosine * vectors[..., 1]], -1)


def to_page(forward_left: np.ndarray) -> np.ndarray:
    """k (forward, left) pairs (e.g. the 14 SELF numbers) -> (k, 2) page (x, y) = (-left, forward): the animal faces up"""
    forward_left = np.asarray(forward_left).reshape(-1, 2)
    return np.column_stack([-forward_left[:, 1], forward_left[:, 0]])


def resultant(angles):
    mean_unit_vector = np.mean(np.exp(1j * np.asarray(angles)))
    return float(abs(mean_unit_vector)), float(np.angle(mean_unit_vector))
