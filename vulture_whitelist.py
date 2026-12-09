# Parameters vulture reports as unused but kept on purpose: they are part of
# SimpleFaceRecognizer's public signature for callers written against the LBPH version.
cascade_path  # face_rec.SimpleFaceRecognizer.__init__
fast_thumbnail  # face_rec.SimpleFaceRecognizer.match_face_gray
