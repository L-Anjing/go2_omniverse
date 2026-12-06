"""Generate an RViz display description from the existing simulated Go2 USD.

Physics continues to use the original USD. Display links are positioned using
measured rigid-body TF; exported meshes are disposable local runtime artifacts.
"""
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


def export_description(stage,robot_path,body_names,runtime):
    runtime=Path(runtime);meshes=runtime/'go2_meshes';meshes.mkdir(exist_ok=True)
    document=ET.Element('robot',name='go2')
    cache=UsdGeom.XformCache(Usd.TimeCode.Default())
    for name in body_names:
        body=stage.GetPrimAtPath(robot_path+'/'+name)
        link_name='base_link' if name=='base' else name
        link=ET.SubElement(document,'link',name=link_name)
        if name!='base':
            joint=ET.SubElement(document,'joint',name='display_'+name,type='floating')
            ET.SubElement(joint,'parent',link='base_link');ET.SubElement(joint,'child',link=link_name)
        if not body.IsValid():continue
        inverse=cache.GetLocalToWorldTransform(body).GetInverse();triangles=[]
        for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or '/collisions/' in str(prim.GetPath()) or prim.HasAPI(UsdPhysics.CollisionAPI):continue
            mesh=UsdGeom.Mesh(prim)
            if UsdGeom.Imageable(prim).ComputeVisibility()==UsdGeom.Tokens.invisible:continue
            points=mesh.GetPointsAttr().Get()
            if points is None or not len(points):continue
            matrix=cache.GetLocalToWorldTransform(prim)
            vertices=np.array([list(inverse.Transform(matrix.Transform(point))) for point in points],dtype=float)
            indices=list(mesh.GetFaceVertexIndicesAttr().Get());offset=0
            for count in mesh.GetFaceVertexCountsAttr().Get():
                face=indices[offset:offset+count];offset+=count
                for k in range(1,count-1):triangles.append(vertices[[face[0],face[k],face[k+1]]])
        if triangles:
            path=meshes/(name+'.stl')
            with path.open('wb') as stream:
                stream.write(b'Go2 display mesh from simulated USD'.ljust(80,b' '));stream.write(struct.pack('<I',len(triangles)))
                for triangle in triangles:
                    normal=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0]);length=np.linalg.norm(normal)
                    if length:normal/=length
                    stream.write(struct.pack('<12fH',*normal,*triangle.reshape(-1),0))
            visual=ET.SubElement(link,'visual');geometry=ET.SubElement(visual,'geometry')
            ET.SubElement(geometry,'mesh',filename=path.as_uri())
    destination=runtime/'go2.urdf';ET.ElementTree(document).write(destination,encoding='utf-8',xml_declaration=True)
    return destination
