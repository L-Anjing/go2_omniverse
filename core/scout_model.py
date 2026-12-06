"""Prepare the original SCOUT model for Isaac URDF import without editing it."""
from pathlib import Path
import os
import xml.etree.ElementTree as ET


def display_description(urdf):
    """RViz resource retrieval requires URI schemes for local mesh files."""
    root=ET.parse(urdf).getroot()
    for mesh in root.findall('.//mesh'):
        filename=mesh.get('filename','')
        if filename.startswith('/'):
            mesh.set('filename',Path(filename).as_uri())
    return ET.tostring(root,encoding='unicode')


def prepare_urdf(description_root, destination):
    package = Path(description_root).resolve()
    tree = ET.parse(package / 'urdf/scout_thermalnav.urdf')
    root = tree.getroot()
    for mesh in root.findall('.//mesh'):
        filename = mesh.get('filename', '')
        prefix = 'package://scout_description/'
        if filename.startswith(prefix):
            path = package / filename[len(prefix):]
            if not path.is_file() and os.environ.get('SCOUT_DESCRIPTION_ROOT'):
                path=Path(os.environ['SCOUT_DESCRIPTION_ROOT']).expanduser()/filename[len(prefix):]
            if not path.is_file():
                raise FileNotFoundError(str(path)+'; set SCOUT_DESCRIPTION_ROOT to an existing scout_description package')
            mesh.set('filename', str(path))
    # The source stores chassis inertia on a mass-only fixed child. Move it to
    # base_link explicitly so import does not give the chassis a default mass.
    base = root.find("link[@name='base_link']")
    inertial_link = root.find("link[@name='inertial_link']")
    if inertial_link is not None:
        inertia = inertial_link.find('inertial')
        if inertia is not None:
            base.append(inertia)
        root.remove(inertial_link)
        root.remove(root.find("joint[@name='inertial_joint']"))
    for transmission in root.findall('transmission'):
        root.remove(transmission)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination, encoding='utf-8', xml_declaration=True)
    return destination
