"""modaem.py - Functions for building modaem models. This module provides the reference 
   implementation for simply building the features of a modaem modelgroundwater simulation.
   This code should be the basis for constructing more-sophisticated tools for preprocessing
   and postprocessing. 
   
   This code may also utilized to build validation and test simulations for modaem testing,
   and conceptual models for new modaem users. 

   Modelers are encouraged to utilize Marimo for a testable, notebook-oriented, modeling 
   experience. An example Marimo notebook is included in the distribution.

   Copyright (c) 2026 Vic Kelson, Kelson Environmental LLC
   All Rights Reserved
"""

from math import sqrt
from typing import Iterable, Callable, Generator
from enum import Enum
from itertools import pairwise

from scipy.interpolate import interp1d


type FloatParameter = float | list[float]

def distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Returns the euclidean distance between two points."""
    return sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def path_interpolator(x: list[float],
                      y: list[float]) -> Callable[[float, float], list[float]]:
    """Provides a distance interpolator along a shape, e.g. for mapping heads.
       a linearly interpolated value is provided for each point in the vector
       as a list of floats.
    """
    lengths = [distance(p1, p2) for p1, p2 in pairwise(zip(x, y))]
    total_length: float = sum(lengths)
    def mapper(start_value: float, end_value: float=None) -> list[float]:
        if end_value is None:
            end_value = start_value
        return [start_value + sum(lengths[:position]) * (end_value - start_value) / total_length
                for position in range(len(lengths) + 1)]
    return mapper


def check_float_parameter(x: list[float],
                          y: list[float],
                          value: FloatParameter) -> list[float]:
    """Allows for a single constant or a sequence of floats as a parameter for element building"""
    if type(value) is not list:
        value = [value for _ in range(len(x))]
    if len(value) != len(x):
        raise ValueError("Float parameter vector is incongruous with the path")
    return value


class AquReferencePoint:
    """Contains the reference flow field of a modaem2 aquifer."""
    def __init__(self, x0: float = 0.0, y0: float = 0.0, head: float = 1.0,
                       Q_x0: float = 0.0, Q_y0: float = 0.0):
        self.x0 = x0
        self.y0 = y0
        self.head = head
        self.Q_x0 = Q_x0
        self.Q_y0 = Q_y0

    def to_modaem(self) -> Generator[str, None, None]:
        yield f"ref ({self.x0}, {self.y0}) {self.head} ({self.Q_x0}, {self.Q_y0})"


class AquBdyFlag(Enum):
    """Boundary condition flags"""
    HEAD = 0
    FLUX = 1
    GHB = 2


class AquBoundaryString:
    def __init__(self,
                 x: list[float],
                 y: list[float],
                 head: float | list[float],
                 flux: float | list[float],
                 ghb_distance: float | list[float],
                 flag: AquBdyFlag,
                 ):

        if len(x) != len(y):
            raise ValueError("x and y must have the same length.")
        self.x = x
        self.y = y
        self.head = check_float_parameter(x, y, head)
        self.flux = check_float_parameter(x, y, flux)
        self.ghb_distance = check_float_parameter(x, y, ghb_distance)
        self.flag = flag

    def to_modaem(self) -> Generator[str, None, None]:
        for p1, p2 in pairwise(zip(self.x, self.y, self.head, self.flux, self.ghb_distance)):
            x1, y1, head1, flux1, ghb_distance1 = p1
            x2, y2, head2, flux2, ghb_distance2 = p2
            head = 0.5 * head1 + head2
            flux = 0.5 * flux1 + flux2
            ghb_distance = 0.5 * ghb_distance1 + ghb_distance2
            yield f"({x1, y1} {head} {flux} {ghb_distance} {self.flag})"


class AquDomain:
    ...


class AquString:
    ...


class Aquifer:
    """Contains the configuration of a modaem2 aquifer."""
    def __init__(self, 
                 bottom: float = 0.0,
                 top: float = 1.0,
                 conductivity: float = 1.0,
                 porosity: float = 0.2,
                 average_head: float = None,):
        assert top > bottom, ValueError("Top elevation must be greater than bottom elevation.")
        assert conductivity > 0, ValueError("Conductivity must be greater than zero.")
        assert porosity > 0, ValueError("Porosity must be greater than zero.")
        assert average_head > bottom, ValueError("Average head must be above the aquifer bottom.")

        self.bottom = bottom
        self.top = top
        self.conductivity = conductivity
        self.porosity = porosity
        # Default the average head to the aquifer top, if it's missing
        if average_head is not None:
            self.average_head = average_head
        else:
            self.average_head = self.bottom + self.top

        self.reference: AquReferencePoint | None = None

        self.domains = list[AquDomain]
        self.strings = list[AquString]
        self.boundary = list[AquBoundaryString]

    def add_reference(self, ref: AquReferencePoint) -> None:
        self.reference = ref

    def add_boundary_string(self, bdy: AquBoundaryString) -> None:
        self.boundary.append(bdy)

    def add_domain(self, domain: AquDomain) -> None:
        self.domains.append(domain)

    def add_string(self, string: AquString) -> None:
        self.strings.append(string)

    def to_modaem(self) -> Generator[str]:
        yield (f"aqu {len(self.domains)} {len(self.strings)} {self.bottom} "
               f"     {self.top - self.bottom} {self.conductivity} {self.porosity} {self.average_head}"
               )

        # Write the aquifer perimeter
        if len(self.perimeter) > 0:
            yield "prm"
            for bdy in iter(self.perimeter):
                yield from bdy.to_modaem()

        # Use the domain entries to write out the polygons of varying properties
        if len(self.domains) > 0:
            yield "dom"
            for dom in iter(self.domains):
                yield from dom.to_modaem()

        # Use the string entries to complete inhomogeneities for problems with common boundaries
        if len(self.strings) > 0:
            yield "str"
            for str in iter(self.strings):
                yield from str.to_modaem()

        # Phew! Finished at last!
        yield "end"




class Wl0Collection:
    """Contains the collection of wells using the WL0 package"""

    class Wl0Well:
        """Contains a well, using the WL0 package"""
        ...

    ...


class Wl1Collection:
    """Contains the collection of head-specified wells using the WL0 package"""

    class W11Well:
        """Contains a well, using the WL1 package"""
        ...

    ...


class Pd0Collection:
    """Contains the collection of ponds using the PD0 package"""

    class Pd0Pond:
        """Contains a pond (circular recharge element), using the PD0 package"""
        ...

    ...


class Ls0Collection:
    """Contains the collection of given line sinks using the LS0 package"""

    class Ls0String:
        """Contains a string of linesinks, using the LS0 package"""
        ...

    ...


class LS1Collection:
    """Contains the collection of head-specified line sinks using the LS1 package"""

    class Ls1String:
        """Contains a string of linesinks, using the LS1 package"""
        ...

    ...


class Ls2Collection:
    """Contains the collection of head-and-resistance line sinks using the LS2 package"""

    class Ls2String:
        """Contains a string of linesinks, using the LS2 package"""
        ...

    ...
