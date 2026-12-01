# Replication data for the integrated ship details manuscript

The base archive contains the original optimization data, figures and reproducible model. The dual-grid directory adds the 8 mm signed fields, held geometry checks, regional kernel controls, strict mass comparisons, coarse-proposal experiments and independent checks of initial and returned contours. The base and dual-grid procedures each retain their versioned protocols and checksums.

Run both commands from this directory using Python 3.12 with the dependencies specified by the two model readmes.

~~~console
python -I -B base/scripts/verify_release.py
python -I -B dual_grid/scripts/verify_supplement.py --base-data base/data
~~~

The verification reconstructs the results from the frozen data. The model readmes describe separate commands for training and solving additional examples.
