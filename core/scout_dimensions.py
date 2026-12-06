"""Measure imported collision geometry against the unchanged inflated footprint."""
import itertools
import json
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics


def measure(stage,base_path,robot_config,destination):
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],useExtentsHint=True,ignoreVisibility=True)
    transforms=UsdGeom.XformCache(Usd.TimeCode.Default())
    base=stage.GetPrimAtPath(base_path)
    inverse=transforms.GetLocalToWorldTransform(base).GetInverse()
    root=stage.GetPrimAtPath(base_path.rsplit('/',1)[0])
    points=[];colliders=[];seen=set()
    for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
        # Aggregate world AABBs lose orientation and grow when rotated back to
        # the body frame. Transform each leaf's local bound directly instead.
        for geometry in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
            path=str(geometry.GetPath())
            if path in seen or not geometry.IsA(UsdGeom.Gprim):continue
            seen.add(path)
            bounds=cache.ComputeUntransformedBound(geometry);r=bounds.GetRange()
            if r.IsEmpty():continue
            lo,hi=r.GetMin(),r.GetMax();matrix=bounds.GetMatrix()
            to_world=transforms.GetLocalToWorldTransform(geometry)
            for corner in itertools.product(*[(lo[i],hi[i]) for i in range(3)]):
                points.append(list(inverse.Transform(to_world.Transform(matrix.Transform(Gf.Vec3d(*corner))))))
            colliders.append(path)
    if not points:
        result=dict(status='NOT_RUN',reason='No imported collision bounds available to USD query')
        destination.write_text(json.dumps(result,indent=2));return result
    points=np.array(points);lo,hi=points.min(axis=0),points.max(axis=0)
    inflation=robot_config['footprint_inflation_m']
    footprint=[robot_config['length']+2*inflation,robot_config['wheel_separation']+robot_config['wheel_width']+2*inflation]
    result=dict(status='MEASURED',source='Imported USD collision leaves in base frame',minimum_base=lo.tolist(),maximum_base=hi.tolist(),size_m=(hi-lo).tolist(),colliders=colliders,
        algorithm_raw_size_m=[robot_config['length'],robot_config['wheel_separation']+robot_config['wheel_width']],
        algorithm_inflated_size_m=footprint,
        contained_by_inflated_footprint=bool(max(abs(lo[0]),abs(hi[0]))<=footprint[0]/2 and max(abs(lo[1]),abs(hi[1]))<=footprint[1]/2))
    destination.write_text(json.dumps(result,indent=2));print('SCOUT_COLLISION_DIMENSIONS '+json.dumps(result),flush=True)
    return result


def measure_urdf(path,robot_config,destination):
    """Exact primitive / conservative mesh bounds from the URDF actually imported."""
    import math
    import struct
    import xml.etree.ElementTree as ET
    from pathlib import Path
    root=ET.parse(path).getroot();transforms={'base_link':np.eye(4)}
    def pose(node):
        t=np.eye(4)
        if node is None:return t
        xyz=list(map(float,node.get('xyz','0 0 0').split()));r,p,y=map(float,node.get('rpy','0 0 0').split())
        cr,sr,cp,sp,cy,sy=math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
        t[:3,:3]=np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])
        t[:3,3]=xyz;return t
    pending=list(root.findall('joint'))
    while pending:
        progressed=False
        for joint in pending[:]:
            parent=joint.find('parent').get('link');child=joint.find('child').get('link')
            if parent in transforms:
                transforms[child]=transforms[parent]@pose(joint.find('origin'));pending.remove(joint);progressed=True
        if not progressed:raise ValueError('Disconnected robot URDF')
    bounds=[]
    for link in root.findall('link'):
        for collision in link.findall('collision'):
            transform=transforms[link.get('name')]@pose(collision.find('origin'));R=transform[:3,:3];center=transform[:3,3]
            geometry=collision.find('geometry');cylinder=geometry.find('cylinder');mesh=geometry.find('mesh');box=geometry.find('box')
            if cylinder is not None:
                radius=float(cylinder.get('radius'));half=float(cylinder.get('length'))/2
                extent=radius*np.sqrt(R[:,0]**2+R[:,1]**2)+half*np.abs(R[:,2]);lo=center-extent;hi=center+extent
            elif box is not None:
                extent=np.abs(R)@np.array(list(map(float,box.get('size').split())))/2;lo=center-extent;hi=center+extent
            elif mesh is not None:
                file=Path(mesh.get('filename').removeprefix('file://'))
                with file.open('rb') as stream:header=stream.read(84)
                count=struct.unpack('<I',header[80:84])[0]
                if file.stat().st_size!=84+50*count:raise ValueError('Expected binary STL collision mesh')
                dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
                vertices=np.fromfile(file,dtype=dtype,offset=84,count=count)['vertices'].reshape(-1,3)
                vertices=vertices*np.array(list(map(float,mesh.get('scale','1 1 1').split())))
                vertices=vertices@R.T+center;lo=vertices.min(axis=0);hi=vertices.max(axis=0)
            else:continue
            bounds.append((lo,hi))
    lo=np.min([b[0] for b in bounds],axis=0);hi=np.max([b[1] for b in bounds],axis=0)
    raw=[robot_config['length'],robot_config['wheel_separation']+robot_config['wheel_width']]
    inflated=np.array(raw)+2*robot_config['footprint_inflation_m']
    result=dict(status='MEASURED',source='URDF collision geometry imported by Isaac',minimum_base=lo.tolist(),maximum_base=hi.tolist(),size_m=(hi-lo).tolist(),algorithm_raw_size_m=raw,algorithm_inflated_size_m=inflated.tolist(),contained_by_inflated_footprint=bool(np.all(np.maximum(np.abs(lo[:2]),np.abs(hi[:2]))<=inflated/2)))
    destination.write_text(json.dumps(result,indent=2));print('ROBOT_COLLISION_DIMENSIONS '+json.dumps(result),flush=True)
    return result
