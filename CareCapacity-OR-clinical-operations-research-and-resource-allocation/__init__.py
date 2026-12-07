"""
CareCapacity-OR-clinical-operations-research-and-resource-allocation.

Two halves that talk to each other:

* planning   - inverse-optimized dose plans and a scored comparison of
               delivery techniques (3D-CRT, IMRT, VMAT) per patient;
* operations - a resource-aware scheduler for linacs, rooms and staff that
               turns the chosen technique into machine time and start dates.
"""

__version__ = "0.4.0"
