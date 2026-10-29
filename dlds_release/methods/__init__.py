"""The methods layer: every computation of the Methods, written once, on the data of dlds_release.data (analyses/ and
kpms/analyses/ call these).

  operators          reading an operator: block profile, read blocks, EVD / SVD, output axis, scalars z and s and their signs, level form
  action_prediction  how an operator predicts the pose change of each phase, and the circular-shift test of that prediction
  nulls              the circular-shift null (three forms), the shuffle test, p values, the test record report(), enrichment
  angles             vector and angle helpers: unit vectors, directions, wrapping, angular velocity, page coordinates
  configuration      where the two animals are relative to each other (shapes, positions, heading groups) and how they move
  timecourse         coefficients around behavior bouts, c_9 pulses, f_15+ events
  decoding           decoding the labels from the coefficients (LOSO AUC, greedy-minimum ladder, session bootstrap)
  refits             Decomposed linear dynamical system: the functions looked for in each re-fitted dictionary

Nothing here imports dlds_release.plotting.
"""
