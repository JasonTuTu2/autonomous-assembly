"""2x4 brick, adapted from James Jessiman's LDraw 3001 (CC BY 4.0).

See docs/bricks.md for attribution and the changes to the nominal geometry.
All lengths in metres. Origin at centre of the open bottom face, long axis X.
"""
import xml.etree.ElementTree as ET
from math import cos, pi, sin, tan

import numpy as np

from planning.structure import HEIGHT, PITCH

LENGTH, WIDTH = .0318, .0158
STUD_RADIUS, STUD_HEIGHT = .0024, .0016
MASS = .00232
STUD_XY = np.array([(x, y) for x in (-1.5, -.5, .5, 1.5)
                    for y in (-.5, .5)]) * PITCH
TUBE_X = (-PITCH, 0., PITCH)


def numbers(values):
    return " ".join(f"{v:.12g}" for v in values)


def parts(visual):
    """Yield name, shape, centre, half sizes and yaw. Tubes are hollow rings."""
    wall = .0015 if visual else .0013
    roof = .0016
    h = (HEIGHT - roof) / 2
    yield "roof", "box", (0, 0, HEIGHT-roof/2), (LENGTH/2, WIDTH/2, roof/2), 0
    for sign in (-1, 1):
        yield f"end{sign}", "box", (sign*(LENGTH-wall)/2, 0, h), (wall/2, WIDTH/2, h), 0
        yield f"side{sign}", "box", (0, sign*(WIDTH-wall)/2, h), (LENGTH/2-wall, wall/2, h), 0
    for i, (x, y) in enumerate(STUD_XY):
        radius = STUD_RADIUS if visual else .00235
        yield f"stud{i}", "cylinder", (x, y, HEIGHT+STUD_HEIGHT/2), (radius, STUD_HEIGHT/2), 0
    segments = 32 if visual else 12
    outer = .0032 if visual else .00305
    inner = .0024
    radius = (outer+inner)/2
    # Keep the tube rims slightly clear of flat supports. The enclosing walls
    # carry the resting load instead of generating 144 redundant rim contacts.
    rim = 0. if visual else .00008
    for i, x in enumerate(TUBE_X):
        for j in range(segments):
            yaw = 2*pi*j/segments
            centre = (x+radius*cos(yaw), radius*sin(yaw), h+rim/2)
            size = ((outer-inner)/2, outer*tan(pi/segments), h-rim/2)
            yield f"tube{i}_{j}", "box", centre, size, yaw


def volume(shape, size):
    if shape == "box":
        return 8*np.prod(size)
    return 2*pi*size[0]**2*size[1]


def add_brick(world, name, position, yaw=0.):
    """Add one independently movable brick to a worldbody element."""
    body = ET.SubElement(world, "body", name=name, pos=numbers(position),
                         quat=numbers((cos(yaw/2), 0, 0, sin(yaw/2))))
    ET.SubElement(body, "freejoint", name=name)
    # Weight visual components by volume so contact clearance never changes inertia.
    total = sum(volume(shape, size) for _, shape, _, size, _ in parts(True))
    for visual in (True, False):
        for label, shape, centre, size, angle in parts(visual):
            if visual:
                attrs = dict(group="2", contype="0", conaffinity="0",
                             rgba=".76 .021 .014 1", mass=str(MASS*volume(shape, size)/total))
            else:
                attrs = dict(group="3", mass="0", rgba="0 .7 1 0", friction=".45 .003 .0001",
                             solref=".002 1", solimp=".95 .99 .0001", priority="1")
            prefix = "view" if visual else "contact"
            ET.SubElement(body, "geom", name=f"{name}_{prefix}_{label}", type=shape,
                          pos=numbers(centre), size=numbers(size),
                          quat=numbers((cos(angle/2), 0, 0, sin(angle/2))), **attrs)
    return body
