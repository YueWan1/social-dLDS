"""The methods of the paper, one module each, in the order of the Methods:

  operators      Block-wise interpretation of operators: block profiles and their shuffle test (operator selection), the leading
                 modes of a block, the scalars z and s an output row reads, the action prediction and the partner-geometry
                 (bearing) prediction, each with its circular-shift test
  configuration  Partner geometry and kinematics: each animal's frame, the relative heading and its four groups, chase / flee speeds
  events         Temporal dynamics: behaviour bouts and the gate around them, c_9 pulses, c_15 events, their averages
  decoders       Behavior decoding: leave-one-session-out logistic regression, the greedy-minimum ladder, the session bootstrap
  nulls          Statistical tests: the circular-shift null, the enrichment of labels, the shuffle test, p values
  curves         binned curves and where they cross a level;  angles: vectors, angles, page coordinates

Every function takes plain arrays and no dataset: what it reads first (an operator f or a block B, its coefficients c), then the
data (X the state at t and X_next at t + 1, one column per transition; labels), the frames used (mask) and the session edges in the
pooled arrays (bounds); options are keywords whose defaults are the paper's settings.  An operator is active where c != 0, its
phases are c > 0 and c < 0.  The analyses (analyses/) take the data from dlds_release/data and call these modules."""
