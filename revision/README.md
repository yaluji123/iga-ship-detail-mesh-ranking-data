# Verification data for the revised ship-detail study

Run python replay.py from the extracted folder with NumPy installed. The script reconstructs the reported hatch peaks from the signed stresses and checks the matched bracket scores against the frozen searches and the separate mesh assessments.

- The hatch folder includes the chosen shapes and the corresponding coordinates of their probes, 24 IGA readouts and 16 Abaqus readouts. The signed stress arrays have one row for each elementary load.
- The bracket folder contains the equal-mass study design, all search trajectories, frozen decision identities, the 32 independent checks, and the patch against the preceding joint-proposal implementation at commit 504efe70.
- The protocol records the hash of the contour-exclusion file with a portable path. The originating protocol hash and the frozen search hashes remain in the comparison output.

The archive replays the reported results from stored stress responses. The live Abaqus input decks and output databases are retained in the analysis workspace. Earlier archives supply the inputs used in the preceding searches. Figures 6 and 7 are supplied as vector PDFs.
