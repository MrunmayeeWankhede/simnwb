"""simnwb: export simulated neural data to NWB so real-data tools can analyse it."""

__version__ = "0.1.0"

from .calcium import INDICATORS, simulate_calcium  # noqa: E402
from .reader import from_nwbfile, read_nwb  # noqa: E402
from .record import SimulationRecord  # noqa: E402
from .writer import to_nwbfile, write_nwb  # noqa: E402

__all__ = ["SimulationRecord", "write_nwb", "to_nwbfile", "read_nwb", "from_nwbfile",
           "simulate_calcium", "INDICATORS", "__version__"]
