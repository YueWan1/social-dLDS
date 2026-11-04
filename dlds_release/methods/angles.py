"""Vector and angle helpers.  An animal's frame has x forward and y to its left (+ angle = toward the left); on the page
the animal faces up with its left on the left."""

from __future__ import annotations

import numpy as np

FPS = 30.0


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def line_angle(a, b):
    """acute angle between the lines along two vectors, deg"""
    return float(np.degrees(np.arccos(min(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), 1.0))))


def angle_deg(v):
    """the direction of (..., 2) vectors in an animal's frame (x forward, y left), deg, + = toward the left"""
    v = np.asarray(v)
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def wrap(a):
    """angle wrapped to [-pi, pi)"""
    return (a + np.pi) % (2 * np.pi) - np.pi


def wrap_deg(a):
    """angle wrapped to [-180, 180) deg"""
    return (a + 180) % 360 - 180


def line_distance_deg(a, b):
    """angle between two axes given as angles in deg, ignoring direction (0..90)"""
    return abs((a - b + 90) % 180 - 90)


def angular_velocity(heading, fps=FPS):
    """deg/s across each step of a heading series in rad; > 0 is a turn toward +y, the animal's left"""
    return np.degrees(wrap(np.diff(heading))) * fps


def head_angle(pose14):
    """the direction of neck -> nose (deg, + = the animal's left) of a 14-number SELF pose (forward, left) x 7 in px"""
    p = np.asarray(pose14).reshape(7, 2)
    return float(angle_deg(p[0] - p[3]))


def to_frame(v, angle):
    """rotate (..., 2) vectors into a frame whose x axis has the given angle"""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def rotation(h):
    return np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])


def to_page(v: np.ndarray) -> np.ndarray:
    """k (forward, left) pairs (e.g. the 14 SELF numbers) -> (k, 2) page (x, y) = (-left, forward): the animal faces up"""
    v = np.asarray(v).reshape(-1, 2)
    return np.column_stack([-v[:, 1], v[:, 0]])


def points_to_page(xy: np.ndarray) -> np.ndarray:
    """(n, 2) points (forward, left) -> page (x, y), as to_page"""
    xy = np.asarray(xy)
    return np.column_stack([-xy[:, 1], xy[:, 0]])


def resultant(a):
    """mean resultant length R and circular mean of angles a"""
    z = np.mean(np.exp(1j * np.asarray(a)))
    return float(abs(z)), float(np.angle(z))
