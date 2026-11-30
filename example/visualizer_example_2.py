import os
import pathlib

from optas.visualize import Visualizer

cwd = pathlib.Path(__file__).parent.resolve()  # path to current working directory

vis = Visualizer(camera_position=[8, 8, 8])
vis.box(position=[0, 2, -1], orientation=[0, 0, 20], euler_degrees=True, rgb=[0, 1, 1])
vis.cylinder(radius=0.1, orientation=[90, 0, 0], euler_degrees=True)  # axis along y
vis.cylinder(  # axis along z, as in URDF
    position=[0, 0, 1],
    radius=0.4,
    height=1.0,
    alpha=0.8,
    rgb=[1, 0, 0],
)
vis.link(axis_scale=2.0)
vis.mesh(
    os.path.join(cwd, "duck.obj"),
    texture_filename=os.path.join(cwd, "duckCM.png"),
    position=[2, 0, 0],
    orientation=[90, 0, -90],
    euler_degrees=True,
)
vis.start()
