"""The methods layer: every analysis of the Methods, written once, on the data of dlds_release.data.

  operators   Reading the operators block by block; Geometry tests: block profile, read blocks, EVD / SVD, output axis, level form
  readout     Pose read-out and its test (V1)
  nulls       Null methodology and significance reporting: per-session circular shifts, p and z, enrichment
  geometry    angles; the two animals' configuration and body-centre kinematics from the keypoints
  timecourse  coefficients around behavior bouts, c_9 pulses, f_15+ events
  syllables   keypoint-MoSeq baseline: the dyadic syllables on the transitions, their angular velocity and enrichment
  decoding    decoding the labels from coefficients or syllables (LOSO AUC, greedy-minimum ladder)
  refits      Decomposed linear dynamical system: the functions looked for in each re-fitted dictionary

Nothing here imports dlds_release.plotting.
"""
